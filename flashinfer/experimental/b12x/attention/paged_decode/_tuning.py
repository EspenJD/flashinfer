"""Configuration contract for paged decode/verify attention."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import (
    capture_autotune_effort,
)

from ._kernel import SMEM_LIMIT, default_max_splits

HEAD_DIMS = ((256, 256), (192, 128), (128, 128), (64, 64))
KV_DTYPES = ("bfloat16", "float8_e4m3fn")
PAGE_SIZES = (64, 128)
MAX_Q_PER_REQ = 16
MAX_SPLITS = 128
DESCALE_LAYOUTS = ("tensor", "request", "head")
DEFAULT_CONSUMER_WARPS = 8
# Sliding-window layers: more splits than this cost more in the merge than they save in the scan.
WINDOW_MAX_SPLITS = 4


def _combine_bytes(head_dim_vo: int, warps: int) -> int:
    """Key-group combine buffers: o fragments + (m, d) per consumer warp."""
    return (warps * (head_dim_vo // 16) * 8 * 32 + 2 * warps * 2 * 32) * 4


def _consumer_warps(query):
    """Consumer warps per CTA; each owns 16 packed (token, head) rows.

    A GQA group that needs more than the default for its full row capacity
    (Ripple: 10 heads x 16 rows) gets them when the combine buffers still fit
    shared memory.  One CTA then holds the whole group, so a full-context layer
    reads the KV range once instead of once per head slice.
    """
    if query.head_dim_vo == 256:
        return 4
    need = (query.group_size * query.max_q_per_req + 15) // 16
    if need > DEFAULT_CONSUMER_WARPS and _combine_bytes(query.head_dim_vo, need) + 2048 <= SMEM_LIMIT:
        return need
    return DEFAULT_CONSUMER_WARPS


@dataclass(frozen=True, kw_only=True)
class PagedDecodeQuery:
    """Geometry and masking contract of one layer family."""

    kv_dtype: str
    num_q_heads: int
    num_kv_heads: int
    head_dim_qk: int
    head_dim_vo: int
    page_size: int
    max_batch: int
    max_q_per_req: int
    window_left: int
    causal: bool
    has_sinks: bool
    descale_layout: str
    sm_count: int
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    @property
    def group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def max_total_q(self) -> int:
        return self.max_batch * self.max_q_per_req


@dataclass(frozen=True, kw_only=True)
class PagedDecodeConfig:
    """Kernel knobs: split-KV partition and CTA organization."""

    split_kv: bool
    max_splits: int
    head_splits: int
    stage_rows: int
    num_stages: int
    min_tiles_per_split: int

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "PagedDecodeConfig":
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"paged_decode config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_query(query: PagedDecodeQuery) -> None:
    if not isinstance(query, PagedDecodeQuery):
        raise TypeError("paged_decode query must be PagedDecodeQuery")
    if query.kv_dtype not in KV_DTYPES:
        raise ValueError(f"KV dtype must be one of {KV_DTYPES}, got {query.kv_dtype!r}")
    if (query.head_dim_qk, query.head_dim_vo) not in HEAD_DIMS:
        raise ValueError(f"head dims must be one of {HEAD_DIMS}")
    if query.page_size not in PAGE_SIZES:
        raise ValueError(f"page size must be one of {PAGE_SIZES}")
    if (
        query.num_kv_heads <= 0
        or query.num_q_heads <= 0
        or query.num_q_heads % query.num_kv_heads
    ):
        raise ValueError("query heads must be a positive multiple of KV heads")
    if not 1 <= query.max_q_per_req <= MAX_Q_PER_REQ:
        raise ValueError(f"max_q_per_req must be in [1, {MAX_Q_PER_REQ}]")
    if query.max_batch <= 0 or query.sm_count <= 0:
        raise ValueError("max_batch and sm_count must be positive")
    if query.window_left < -1:
        raise ValueError("window_left must be -1 (none) or nonnegative")
    if query.descale_layout not in DESCALE_LAYOUTS:
        raise ValueError(f"descale_layout must be one of {DESCALE_LAYOUTS}")
    if not any(_rows_fit(query, hs) for hs in _head_split_choices(query)):
        raise ValueError("no head split fits the query rows into one CTA")


def _head_split_choices(query: PagedDecodeQuery) -> tuple[int, ...]:
    # A sliding-window layer scans a bounded window, so finer GQA slices cost no long-context KV
    # rereads. Groups that are not a power of two (Ripple: 10 = 2 x 5) need their own divisors
    # there, or the whole group lands in two CTAs per KV head and the layer runs on 16 SMs.
    sizes = (1, 2, 4, 5, 8, 10, 16) if _is_window(query) else (1, 2, 4, 8, 16)
    return tuple(hs for hs in sizes if query.group_size % hs == 0)


def _rows_fit(query: PagedDecodeQuery, head_splits: int) -> bool:
    rows = (query.group_size // head_splits) * query.max_q_per_req
    return (rows + 15) // 16 <= _consumer_warps(query)


def _stage_bytes(query: PagedDecodeQuery, stage_rows: int, num_stages: int) -> int:
    """Shared payload: the K/V stage ring, reused afterwards by the combine."""
    plane = stage_rows * 128  # one 128-byte TMA plane row per token
    if query.kv_dtype == "float8_e4m3fn":
        planes = (query.head_dim_qk + 127) // 128 + (query.head_dim_vo + 127) // 128
    else:
        planes = (query.head_dim_qk + query.head_dim_vo) // 64
    combine = _combine_bytes(query.head_dim_vo, _consumer_warps(query))
    return max(planes * num_stages * plane, combine)


def _split_budget(query: PagedDecodeQuery, head_splits: int) -> int:
    return default_max_splits(
        query.max_batch,
        query.num_kv_heads,
        query.sm_count,
        MAX_SPLITS,
        head_splits=head_splits if query.head_dim_vo == 256 else 1,
    )


def _is_window(query: PagedDecodeQuery) -> bool:
    return query.causal and query.window_left >= 0


def _window_splits(query: PagedDecodeQuery, head_splits: int) -> int:
    """Window splits that keep one CTA per SM (Ripple, 16 rows, 1024-token window, 188 SMs:
    5 slices x 4 splits = 160 CTAs run a layer in 12 us; unsplit 21 us; 8 splits 16 us)."""
    ctas = max(query.max_batch * query.num_kv_heads * head_splits, 1)
    return max(1, min(WINDOW_MAX_SPLITS, query.sm_count // ctas))


def default_config(query: PagedDecodeQuery, device=None) -> PagedDecodeConfig:
    """Measured defaults on SM120 (RTX PRO 6000, 188 SMs).

    Full-context layers split the KV range across CTAs.  Sliding-window layers
    scan one window per request: the GQA group is sliced across CTAs, and the
    window is split too while the CTAs still fit one wave.  Non-causal
    (speculative-drafter) layers pick by batch size.
    """
    hs_choices = [hs for hs in _head_split_choices(query) if _rows_fit(query, hs)]
    if not query.causal:
        if query.max_batch <= 2:
            split, hs = True, 4
        elif query.max_batch <= 12:
            split, hs = True, 1
        else:
            split, hs = False, 2
    elif query.window_left < 0:
        split, hs = True, 1
    else:
        split, hs = False, 4
    if hs not in hs_choices:
        hs = min(hs_choices, key=lambda value: abs(value - hs))
    # FP8 stages are half the bytes, so the ring runs deeper.
    stages = (
        (16 if query.head_dim_qk <= 128 else 12)
        if query.kv_dtype == "float8_e4m3fn"
        else 9
    )
    while stages > 2 and _stage_bytes(query, 16, stages) + 2048 > SMEM_LIMIT:
        stages -= 1
    if _is_window(query):
        splits = _window_splits(query, hs)
        split = splits > 1
    else:
        splits = _split_budget(query, hs) if split else 1
    return PagedDecodeConfig(
        split_kv=split,
        max_splits=splits,
        head_splits=hs,
        stage_rows=16,
        num_stages=stages,
        min_tiles_per_split=4,
    )


def validate_config(
    query: PagedDecodeQuery, config: PagedDecodeConfig, device=None
) -> None:
    if not isinstance(config, PagedDecodeConfig):
        raise TypeError("paged_decode config must be PagedDecodeConfig")
    if config.head_splits not in _head_split_choices(query) or not _rows_fit(
        query, config.head_splits
    ):
        raise ValueError(
            f"head_splits={config.head_splits} does not fit the query rows"
        )
    if config.stage_rows not in (16, 32) or query.page_size % config.stage_rows:
        raise ValueError("stage_rows must be 16 or 32 and divide the page size")
    if config.num_stages < 2 or (
        _stage_bytes(query, config.stage_rows, config.num_stages) + 2048 > SMEM_LIMIT
    ):
        raise ValueError("stage ring does not fit shared memory")
    if config.min_tiles_per_split < 1:
        raise ValueError("min_tiles_per_split must be positive")
    if config.split_kv:
        if not 1 <= config.max_splits <= MAX_SPLITS:
            raise ValueError(f"max_splits must be in [1, {MAX_SPLITS}]")
    elif config.max_splits != 1:
        raise ValueError("unsplit configs use max_splits=1")


def _validate_query(query, device):
    validate_query(query)


def _parameters(query, device):
    hs = default_config(query, device).head_splits
    # Short synthetic contexts favor head slices that reread KV at long context.
    return ParameterSpace.create(
        TUNING.knobs,
        values={"head_splits": _head_split_choices(query)},
        predicates=(lambda p: _rows_fit(query, p["head_splits"]),),
        efficiency_predicates=(lambda p: p["head_splits"] == hs,),
        autotune_effort=query.autotune_effort,
    )


def _materialize(query, device, choice):
    base = default_config(query, device)
    config = {**base.to_dict(), **dict(choice)}
    if _is_window(query):
        config["max_splits"] = _window_splits(query, config["head_splits"])
        config["split_kv"] = config["max_splits"] > 1
    elif query.head_dim_vo == 256 and config["split_kv"]:
        config["max_splits"] = _split_budget(query, config["head_splits"])
    return PagedDecodeConfig(**config)


TUNING = TuningContract(
    component_id="attention.paged_decode",
    query_schema_version=23,
    config_schema_version=22,
    query_fields=frozenset(field.name for field in fields(PagedDecodeQuery)),
    config_fields=frozenset(field.name for field in fields(PagedDecodeConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: PagedDecodeConfig(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(Knob(name="head_splits", values=None, binding=ParameterBinding.COMPILE),),
    candidate_contract_version=7,
    parameters=_parameters,
    materialize=_materialize,
)
