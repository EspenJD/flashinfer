"""Launch space and contracts of the swapped MXFP8 A16 decode lowering (``a16_backend="swap"``).

The swap kernel (``_swap.py``) gives the fused lowering's bits at the same ``split_k``, so a
selection may trade a fused choice for a swap one only at an unchanged split. Knobs reuse the
A16 fields: ``split_k`` is the K slice count, ``tile_k`` the staged K step (64/128/256) and
``mma_warps`` the consumer warps (4/8). ``tile_m`` is the token capacity: 64 (one token group)
or 128 (two groups of up to 64 tokens). Each consumer warp owns 32 weight rows of the unit and
every token of its group, so one decoded weight fragment feeds up to eight token tiles of eight.
Row warps = ``mma_warps / groups`` (4 or 8) and ``tile_n = 32 * row warps`` weight rows per
unit. Pipeline depth and the persistent grid follow from the tile, the row count and the device.
"""

from __future__ import annotations

from ._fused_tuning import fused_supported, fused_workspace_bytes

SWAP_ROWS = 128  # rows one call covers
SWAP_GROUP_ROWS = 64  # tokens per consumer warp: eight tiles of eight
SWAP_TILE_M = (64, 128)
SWAP_TILE_K = (64, 128, 256)
SWAP_SPLIT_K = (1, 2, 4, 8)
SWAP_WARPS = (4, 8)
# SM120 opt-in shared memory per block is 99 KiB; the ring and its mbarriers are all of it.
SWAP_SMEM_LIMIT = 99 << 10
SWAP_SMEM_SLACK = 256  # allocator alignment headroom
SWAP_MAX_STAGES = 8


def swap_geometry(tile_m, mma_warps):
    """(row warps, token groups) of a swap config."""
    groups = tile_m // SWAP_GROUP_ROWS
    return mma_warps // max(1, groups), groups


def swap_stage_bytes(num_tokens, warps, tile_k, groups=1):
    """One ring stage: raw weight rows, activation rows and the UE8M0 128x4 scale blocks it spans.

    Rows are unpadded; an XOR swizzle of their 16-byte chunks keeps the fragment loads
    conflict-free (``ld.shared.u32`` weights, ``ld.shared.v2.b32`` activations).
    """
    token_tiles = -(-num_tokens // (8 * groups)) * groups  # whole tiles for every token group
    weights = 32 * warps * tile_k
    activations = 8 * token_tiles * 2 * tile_k
    scales = 32 * warps // 128 * max(1, tile_k // 128) * 512
    return -(-(weights + activations + scales) // 128) * 128


def swap_stages(num_tokens, warps, tile_k, groups=1):
    """As many stages as fit (up to 8); fewer than 2 means the tile does not fit."""
    stage = swap_stage_bytes(num_tokens, warps, tile_k, groups)
    return min(SWAP_MAX_STAGES, (SWAP_SMEM_LIMIT - SWAP_SMEM_SLACK) // (stage + 16))


def swap_ctas(query, config, sm_count):
    """Persistent grid: one CTA per SM, at most one per (row block, K slice) unit."""
    warps, _ = swap_geometry(config.tile_m, config.mma_warps)
    units = query.out_features // (32 * warps) * config.split_k
    return min(units, sm_count)


def swap_supported(query, device):
    return (
        fused_supported(query, device)
        and 1 <= query.num_tokens <= SWAP_ROWS
        and query.out_features % 128 == 0
    )


swap_workspace_bytes = fused_workspace_bytes


def validate_swap(query, config, device):
    """Raise ValueError unless the swap lowering can run this configuration."""
    if config.mode != "a16" or not swap_supported(query, device):
        raise ValueError("swap A16 requires unpadded MXFP8 A16 on SM120/SM121 with <= 128 rows")
    if config.dense_config is not None or config.fuse_swiglu:
        raise ValueError("swap A16 has no dense configuration or fused SwiGLU")
    if not _geometry_ok(config.tile_m, config.tile_n, config.mma_warps, config.tile_k, config.split_k):
        raise ValueError("invalid swap A16 launch geometry")
    if query.num_tokens > config.tile_m:
        raise ValueError("swap A16 tile_m is the token capacity")
    if query.out_features % config.tile_n or query.padded_in_features % (
        config.split_k * max(128, config.tile_k)
    ):
        raise ValueError("swap A16 rows must divide N and each K slice must be whole K steps and scale blocks")
    if swap_stages(query.num_tokens, *_warps_groups(config.tile_m, config.mma_warps, config.tile_k)) < 2:
        raise ValueError("swap A16 ring needs two stages in shared memory")
    if (
        query.workspace_nbytes is not None
        and query.workspace_nbytes < swap_workspace_bytes(query, config)
    ):
        raise ValueError("caller workspace is too small for swap A16 split-K")


def swap_candidate(query, device, parameters):
    """Geometries worth racing; ``validate_swap`` still owns legality."""
    tile_m, split = parameters["tile_m"], parameters["split_k"]
    if (
        not _geometry_ok(tile_m, parameters["tile_n"], parameters["mma_warps"], parameters["tile_k"], split)
        or query.num_tokens > tile_m
        # a second token group only pays once one group's eight tiles are full
        or (tile_m > SWAP_GROUP_ROWS and query.num_tokens <= SWAP_GROUP_ROWS)
        or query.out_features % parameters["tile_n"]
        or query.padded_in_features % (split * max(128, parameters["tile_k"]))
    ):
        return False
    warps, groups = swap_geometry(tile_m, parameters["mma_warps"])
    sms = device.sm_count if device is not None else 1
    # Another K slice only pays while the units do not yet cover the SMs twice.
    if split > 1 and query.out_features // (32 * warps) * (split // 2) >= 2 * sms:
        return False
    if (
        query.workspace_nbytes is not None
        and query.workspace_nbytes
        < (split * query.num_tokens * query.out_features * 4 if split > 1 else 0)
    ):
        return False
    return swap_stages(query.num_tokens, warps, parameters["tile_k"], groups) >= 2


def _geometry_ok(tile_m, tile_n, mma_warps, tile_k, split):
    if tile_m not in SWAP_TILE_M or mma_warps not in SWAP_WARPS:
        return False
    warps, groups = swap_geometry(tile_m, mma_warps)
    return (
        warps * groups == mma_warps
        and warps in (4, 8)  # four row warps cover the 128 rows of one UE8M0 scale block
        and tile_n == 32 * warps
        and tile_k in SWAP_TILE_K
        and split in SWAP_SPLIT_K
    )


def _warps_groups(tile_m, mma_warps, tile_k):
    warps, groups = swap_geometry(tile_m, mma_warps)
    return warps, tile_k, groups


def swap_equivalence(config):
    return {
        "mode": "a16",
        "backend": "swap",
        "tile_m": config.tile_m,
        "tile_k": config.tile_k,
        "split_k": config.split_k,
        "warps": config.mma_warps,
    }
