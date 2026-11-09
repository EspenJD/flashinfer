"""Launch space and contracts of the fused MXFP8 A16 lowering (``a16_backend="fused"``).

The knobs reuse the A16 fields: ``tile_m``/``tile_n``/``tile_k`` are the CTA tile,
``split_k`` the number of K slices (FP32 partials plus one ordered reduction) and
``mma_warps`` the warp count. Pipeline depth follows from the tile (``fused_stages``).
"""

from __future__ import annotations

from typing import NamedTuple

FUSED_TILE_M = (16, 32, 64, 128)
FUSED_TILE_N = (64, 128, 256)
FUSED_TILE_K = (64, 128)
FUSED_SPLIT_K = (1, 2, 4, 8)
FUSED_WARPS = (4, 8)
# SM120 opt-in shared memory per block is 99 KiB; keep headroom for the compiler.
FUSED_SMEM_LIMIT = 96 << 10


def _stage_bytes(tile_m, tile_n, tile_k):
    return tile_m * tile_k * 2 + tile_n * tile_k


def fused_stages(config):
    """Pipeline depth: 4 stages up to 16 KiB per stage, else 3, else 2 when 3 do not fit.

    The 2-stage fallback only admits tiles that were rejected before (m32n128k128,
    m64n128k128, m64n256k64, m128n64k128, m128n256k64); every tile that fit keeps its
    depth, so recorded selections compile to the same programs. Depth never changes the bits:
    each output is one FP32 chain over its K slice in k16 order at any launch geometry.
    """
    stage = _stage_bytes(config.tile_m, config.tile_n, config.tile_k)
    if stage <= 16 << 10:
        return 4
    decoded = config.tile_n * config.tile_k * 2
    return 3 if 3 * stage + decoded <= FUSED_SMEM_LIMIT else 2


def fused_smem_bytes(config):
    """Pipelined BF16 activation + E4M3 weight stages and one decoded BF16 weight tile."""
    stage = _stage_bytes(config.tile_m, config.tile_n, config.tile_k)
    return fused_stages(config) * stage + config.tile_n * config.tile_k * 2


def fused_supported(query, device):
    return (
        query.recipe == "mxfp8"
        and query.activation_mode != "quantized"
        and query.source_activation == "identity"
        and query.in_features == query.padded_in_features
        and query.padded_in_features % 128 == 0
        and query.out_features % 64 == 0
        and query.source_contiguous
        and query.source_aligned
        and device is not None
        and device.compute_capability in ((12, 0), (12, 1))
    )


def _row_tiles(rows):
    """Row tiles worth racing: the covering power of two and the one below it."""
    cover = max(16, 1 << (max(rows, 1) - 1).bit_length())
    return tuple(t for t in FUSED_TILE_M if t in (cover, cover // 2) or (cover > 128 and t >= 64))


def _tiles(query, tile_m, tile_n):
    return -(-query.num_tokens // tile_m) * (query.out_features // tile_n)


def fused_workspace_bytes(query, config):
    if config.split_k == 1:
        return 0
    return config.split_k * query.num_tokens * query.out_features * 4


def validate_fused(query, config, device):
    """Raise ValueError unless the fused lowering can run this configuration."""
    if config.mode != "a16" or not fused_supported(query, device):
        raise ValueError("fused A16 requires unpadded MXFP8 A16 on SM120/SM121")
    if config.dense_config is not None or config.fuse_swiglu:
        raise ValueError("fused A16 has no dense configuration or fused SwiGLU")
    if (
        config.tile_m not in FUSED_TILE_M
        or config.tile_n not in FUSED_TILE_N
        or config.tile_k not in FUSED_TILE_K
        or config.split_k not in FUSED_SPLIT_K
        or config.mma_warps not in FUSED_WARPS
    ):
        raise ValueError("invalid fused A16 launch geometry")
    if query.out_features % config.tile_n or query.padded_in_features % (
        config.split_k * config.tile_k
    ):
        raise ValueError("fused A16 tiles must divide N and each K slice")
    if fused_smem_bytes(config) > FUSED_SMEM_LIMIT:
        raise ValueError("fused A16 tile exceeds shared memory")
    if (
        query.workspace_nbytes is not None
        and query.workspace_nbytes < fused_workspace_bytes(query, config)
    ):
        raise ValueError("caller workspace is too small for fused A16 split-K")


def fused_candidate(query, device, parameters):
    """Tiles worth racing; ``validate_fused`` still owns legality."""
    tile_m, tile_n = parameters["tile_m"], parameters["tile_n"]
    tile_k, split = parameters["tile_k"], parameters["split_k"]
    warps = parameters["mma_warps"]
    if (
        tile_m not in _row_tiles(query.num_tokens)
        or tile_n not in FUSED_TILE_N
        or tile_k not in FUSED_TILE_K
        or split not in FUSED_SPLIT_K
        or warps not in FUSED_WARPS
        or query.out_features % tile_n
        or query.padded_in_features % (split * tile_k)
    ):
        return False
    if tile_k == 128 and tile_m > 64:
        return False
    # Eight warps for 128x128-element tiles and up, four below 64x128; both at 64x128.
    if (warps == 8) != (tile_m * tile_n >= 128 * 128) and tile_m * tile_n != 64 * 128:
        return False
    tiles = _tiles(query, tile_m, tile_n)
    sms = device.sm_count if device is not None else 1
    if split > 1 and (tiles >= sms or tiles * split > 2 * sms):
        return False
    tile = _Tile(tile_m, tile_n, tile_k, split)
    if (
        query.workspace_nbytes is not None
        and query.workspace_nbytes < fused_workspace_bytes(query, tile)
    ):
        return False
    return fused_smem_bytes(tile) <= FUSED_SMEM_LIMIT


class _Tile(NamedTuple):
    tile_m: int
    tile_n: int
    tile_k: int
    split_k: int


def fused_equivalence(config):
    return {
        "mode": "a16",
        "backend": "fused",
        "tile_m": config.tile_m,
        "tile_n": config.tile_n,
        "tile_k": config.tile_k,
        "split_k": config.split_k,
        "warps": config.mma_warps,
    }
