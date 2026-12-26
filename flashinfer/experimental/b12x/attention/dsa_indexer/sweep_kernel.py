"""Persistent scorer for long index searches: few blocks sweep the live key tiles of their query tiles.

Same scores as ``DSAContiguousLogitsPrefillKernel`` (same tiles, same order of every sum), another schedule:

* ``ctas`` blocks share the live tiles evenly instead of one block per (query tile, key tile). A supertile without
  visible keys costs one read of the row ends, not a launch of thousands of blocks that exit.
* The queries of a query tile are staged once for the whole sweep.
* A key tile lives in registers for all heads, so its shared-memory slot takes the next tile during the matrix work.
"""

from __future__ import annotations

from functools import lru_cache
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import dsl_user_op

from b12x._lib import pipeline as b12x_pipeline
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_left_half_b16,
    ldmatrix_m8n8x4_right_half_b16,
    shared_ptr_to_u32,
    st_global_v2_f32,
)
from b12x._lib.intrinsics.mma import mxfp8_mma_m16n8k32_f32_e4m3
from b12x.attention._shared.cute import copy as cute_copy
from b12x.attention._shared.cute import ops as attention_ops
from b12x.attention.dsa_indexer import contiguous_kernel as contiguous

_BLOCK_Q = 32
_BLOCK_K = 256
_HEAD_DIM = 128
_WARPS_K = 4
_NUM_KV = 4  # 16-row key fragments per warp
_NUM_PAIRS = _HEAD_DIM // 32  # K=32 matrix steps per head
_THREADS = 256
_MAX_Q_TILES = _THREADS  # one thread reads the row ends of one query tile
_Q_STAGE_BYTES = _BLOCK_Q * _HEAD_DIM

SWEEP_HEADS = (8,)
SWEEP_CTAS = 376  # two rounds over the 188 SMs of the largest SM120 part


def sweep_enabled() -> bool:
    return os.environ.get("B12X_DSA_SWEEP", "0") == "1"


def supports_sweep(*, valid_q_rows: int, num_heads: int) -> bool:
    return int(num_heads) in SWEEP_HEADS and int(valid_q_rows) <= _MAX_Q_TILES * _BLOCK_Q


@dsl_user_op
def _red_shared_max_s32(address: Int32, value: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(address).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "red.shared.max.s32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@lru_cache(maxsize=4)
def _shared_storage_cls(heads: int):
    class SharedStorage:
        pass

    SharedStorage.__annotations__ = {
        "mbar_k": cute.struct.MemRange[cutlass.Int64, 1],
        "widest": cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 1], 16],
        "live": cute.struct.Align[cute.struct.MemRange[cutlass.Int32, _MAX_Q_TILES], 16],
        "k_perm": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _BLOCK_K * _HEAD_DIM], 1024],
        "q_bytes": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _Q_STAGE_BYTES * heads], 1024],
        "w": cute.struct.Align[cute.struct.MemRange[cutlass.Float32, _BLOCK_Q * heads], 16],
    }
    return cute.struct(SharedStorage)


@cute.jit
def _next_live(item: Int32, last: Int32, widest: Int32, s_live: cute.Tensor) -> Int32:
    """First work item from ``item`` on whose key tile is visible to its query tile (``last`` or more: none)."""
    found = Int32(0)
    while (item < last) & (found == Int32(0)):
        q_tile = item // widest
        if item - q_tile * widest < Int32(s_live[q_tile]):
            found = Int32(1)
        else:
            item = (q_tile + Int32(1)) * widest
    return item


class DSASweepLogitsKernel:
    def __init__(self, *, heads: int, ctas: int = SWEEP_CTAS):
        self.heads = int(heads)
        self.ctas = int(ctas)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        weights: cute.Tensor,
        k_quant_bytes: cute.Tensor,
        k_tma_desc_ptrs: cute.Tensor,
        k_scales: cute.Tensor,
        k_start: cute.Tensor,
        k_end: cute.Tensor,
        logits_out: cute.Tensor,
        tile_logits: cute.Tensor,
        block_scores: cute.Tensor,
        valid_q_rows: Int32,
        valid_k_rows: Int32,
        num_blocks_out: Int32,
        k_tile_offset: Int32,
        output_num_k_tiles: Int32,
        write_invalid_logits: Int32,
        stream: cuda.CUstream,
    ):
        k_tma_source = contiguous._make_contiguous_k_tma_source(k_quant_bytes)
        tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            k_tma_source,
            contiguous._make_contiguous_k_tma_smem_layout(_BLOCK_K),
            (_BLOCK_K, _HEAD_DIM),
            1,
        )
        self.kernel(
            q_u32,
            weights,
            tma_tensor_k,
            k_scales,
            k_end,
            tile_logits,
            valid_q_rows,
            k_tile_offset,
            output_num_k_tiles,
            tma_atom_k,
        ).launch(grid=(self.ctas, 1, 1), block=[_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        weights: cute.Tensor,
        k_tma_tensor: cute.Tensor,
        k_scales: cute.Tensor,
        k_end: cute.Tensor,
        tile_logits: cute.Tensor,
        valid_q_rows: Int32,
        k_tile_offset: Int32,
        output_num_k_tiles: Int32,
        tma_atom_k: cute.CopyAtom,
    ):
        tx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        heads = self.heads
        lane = tx % Int32(32)
        warp_idx = tx // Int32(32)
        warp_k = warp_idx % Int32(_WARPS_K)
        warp_q = warp_idx // Int32(_WARPS_K)
        valid_q_rows = Int32(valid_q_rows)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(_shared_storage_cls(heads))
        mbar_k = storage.mbar_k.data_ptr()
        widest_addr = shared_ptr_to_u32(storage.widest.data_ptr())
        s_widest = storage.widest.get_tensor(cute.make_layout((1,), stride=(1,)))
        s_live = storage.live.get_tensor(cute.make_layout((_MAX_Q_TILES,), stride=(1,)))
        k_base = shared_ptr_to_u32(storage.k_perm.data_ptr())
        q_base = shared_ptr_to_u32(storage.q_bytes.data_ptr())
        w_base = shared_ptr_to_u32(storage.w.data_ptr())
        s_w = storage.w.get_tensor(cute.make_layout((_BLOCK_Q * heads,), stride=(1,)))
        s_k_bytes = storage.k_perm.get_tensor(cute.make_layout((_BLOCK_K * _HEAD_DIM,), stride=(1,)))
        s_k_stage = cute.make_tensor(
            s_k_bytes.iterator, contiguous._make_contiguous_k_tma_smem_stage_layout(_BLOCK_K)
        )
        load_k_tma, _, _ = cute_copy.tma_get_copy_fn(
            tma_atom_k,
            0,
            cute.make_layout(1),
            cute.local_tile(k_tma_tensor, (_BLOCK_K, _HEAD_DIM), (None, 0)),
            s_k_stage,
        )

        # Key tiles that each query tile can see, and the widest of them.
        if tx == Int32(0):
            cute.arch.mbarrier_init(mbar_k, Int32(1))
            s_widest[Int32(0)] = Int32(0)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        num_q_tiles = (valid_q_rows + Int32(_BLOCK_Q - 1)) // Int32(_BLOCK_Q)
        visible = Int32(0)
        if tx < num_q_tiles:
            for row in cutlass.range_constexpr(_BLOCK_Q):
                q_row = tx * Int32(_BLOCK_Q) + Int32(row)
                if q_row < valid_q_rows:
                    row_end = Int32(k_end[q_row])
                    if row_end > visible:
                        visible = row_end
            visible = (visible + Int32(_BLOCK_K - 1)) // Int32(_BLOCK_K) - Int32(k_tile_offset)
            if visible > Int32(output_num_k_tiles):
                visible = Int32(output_num_k_tiles)
            if visible < Int32(0):
                visible = Int32(0)
            _red_shared_max_s32(widest_addr, visible)
        s_live[tx] = visible
        cute.arch.sync_threads()
        widest = Int32(s_widest[Int32(0)])

        # An even share of the (query tile, key tile) rectangle, in query-major order.
        total = num_q_tiles * widest
        share = total // Int32(self.ctas)
        extra = total - share * Int32(self.ctas)
        first = cta * share + (cta if cta < extra else extra)
        last = first + share + (Int32(1) if cta < extra else Int32(0))

        if first < last:
            item = _next_live(first, last, widest, s_live)
            staged_q = Int32(-1)
            phase = Int32(0)
            producer = b12x_pipeline.PipelineStateSimple(1, Int32(0))
            if item < last and warp_idx == Int32(0):
                cpasync.prefetch_descriptor(tma_atom_k)
                contiguous._issue_contiguous_k_tma_copy(
                    load_k_tma,
                    producer,
                    mbar_k,
                    Int32(_BLOCK_K * _HEAD_DIM),
                    item - (item // widest) * widest + Int32(k_tile_offset),
                )

            k_regs = cute.make_rmem_tensor(
                cute.make_layout((_NUM_KV, _NUM_PAIRS, 4), stride=(4 * _NUM_PAIRS, 4, 1)), Uint32
            )
            score = cute.make_rmem_tensor(cute.make_layout((_NUM_KV, 8), stride=(8, 1)), Float32)
            acc = cute.make_rmem_tensor(cute.make_layout((_NUM_KV, 8), stride=(8, 1)), Float32)
            scales = cute.make_rmem_tensor(cute.make_layout((_NUM_KV, 2, 2), stride=(4, 2, 1)), Float32)
            unit_scale = Uint32(0x7F7F7F7F)
            row_vecs = Int32(_HEAD_DIM // 16)
            lane_group = lane // Int32(4)
            lane_pair = Int32(2) * (lane % Int32(4))
            q_local0 = warp_q * Int32(16) + lane_group

            while item < last:
                q_tile = item // widest
                k_tile = item - q_tile * widest
                q_tile_base = q_tile * Int32(_BLOCK_Q)
                following = _next_live(item + Int32(1), last, widest, s_live)

                if q_tile != staged_q:
                    # Every warp is done with the old queries.
                    cute.arch.sync_threads()
                    stage_row = tx // Int32(8)
                    stage_col = tx % Int32(8)
                    q_row = q_tile_base + stage_row
                    in_bounds = Int32(1) if q_row < valid_q_rows else Int32(0)
                    stage_offset = contiguous._permuted_offset_128b(stage_row, stage_col, row_vecs) * Int32(16)
                    for head in cutlass.range_constexpr(heads):
                        contiguous.cp_async_128b_pred(
                            q_base + Int32(head * _Q_STAGE_BYTES) + stage_offset,
                            get_ptr_as_int64(
                                q_u32,
                                (q_row * Int32(heads) + Int32(head)) * Int32(_HEAD_DIM // 4) + stage_col * Int32(4),
                            ),
                            in_bounds,
                        )
                    cute.arch.cp_async_commit_group()
                    w_linear = tx
                    while w_linear < Int32(_BLOCK_Q * heads):
                        w_row = q_tile_base + w_linear // Int32(heads)
                        s_w[w_linear] = (
                            Float32(weights[w_row, w_linear % Int32(heads)]) if w_row < valid_q_rows else Float32(0.0)
                        )
                        w_linear += Int32(_THREADS)
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    staged_q = q_tile

                # The key tile moves to registers; its slot is free for the next one after the barrier.
                k_row_base = (k_tile + Int32(k_tile_offset)) * Int32(_BLOCK_K) + warp_k * Int32(_NUM_KV * 16)
                for kv in cutlass.range_constexpr(_NUM_KV):
                    for half in cutlass.range_constexpr(2):
                        for odd in cutlass.range_constexpr(2):
                            scales[kv, half, odd] = Float32(
                                k_scales[k_row_base + Int32(kv * 16 + half * 8 + odd) + lane_pair]
                            )
                cute.arch.mbarrier_wait(mbar_k, phase=phase)
                phase = phase ^ Int32(1)
                k_offset = contiguous._permuted_offset_128b(
                    warp_k * Int32(_NUM_KV * 16) + Int32(8) * (lane // Int32(16)) + lane % Int32(8),
                    (lane % Int32(16)) // Int32(8),
                    row_vecs,
                )
                for pair in cutlass.range_constexpr(_NUM_PAIRS):
                    k_cursor = k_offset
                    for kv in cutlass.range_constexpr(_NUM_KV):
                        address = contiguous._smem_addr_from_b128_offset(k_base, k_cursor)
                        b0_k0, b1_k0 = ldmatrix_m8n8x4_left_half_b16(address)
                        b0_k1, b1_k1 = ldmatrix_m8n8x4_right_half_b16(address)
                        k_regs[kv, pair, 0] = b0_k0
                        k_regs[kv, pair, 1] = b0_k1
                        k_regs[kv, pair, 2] = b1_k0
                        k_regs[kv, pair, 3] = b1_k1
                        k_cursor = contiguous._advance_offset_by_row_128b(k_cursor, Int32(16), row_vecs)
                    k_offset = contiguous._advance_offset_by_column_128b_2(k_cursor, pair) - Int32(
                        _NUM_KV * 16
                    ) * row_vecs
                cute.arch.sync_threads()
                if following < last and warp_idx == Int32(0):
                    contiguous._issue_contiguous_k_tma_copy(
                        load_k_tma,
                        producer,
                        mbar_k,
                        Int32(_BLOCK_K * _HEAD_DIM),
                        following - (following // widest) * widest + Int32(k_tile_offset),
                    )

                for kv in cutlass.range_constexpr(_NUM_KV):
                    for reg in cutlass.range_constexpr(8):
                        acc[kv, reg] = Float32(0.0)
                for head in cutlass.range_constexpr(heads):
                    for kv in cutlass.range_constexpr(_NUM_KV):
                        for reg in cutlass.range_constexpr(8):
                            score[kv, reg] = Float32(0.0)
                    for pair in cutlass.range_constexpr(_NUM_PAIRS):
                        q_address = q_base + Int32(head * _Q_STAGE_BYTES) + contiguous._permuted_offset_128b(
                            warp_q * Int32(16) + (lane & Int32(15)), Int32(2 * pair) + (lane >> Int32(4)), row_vecs
                        ) * Int32(16)
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(q_address)
                        for kv in cutlass.range_constexpr(_NUM_KV):
                            for part in cutlass.range_constexpr(2):
                                d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                    score[kv, 4 * part],
                                    score[kv, 4 * part + 1],
                                    score[kv, 4 * part + 2],
                                    score[kv, 4 * part + 3],
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    k_regs[kv, pair, 2 * part],
                                    k_regs[kv, pair, 2 * part + 1],
                                    unit_scale,
                                    unit_scale,
                                )
                                score[kv, 4 * part] = d0
                                score[kv, 4 * part + 1] = d1
                                score[kv, 4 * part + 2] = d2
                                score[kv, 4 * part + 3] = d3
                    w0 = contiguous.ld_shared_f32(w_base + (q_local0 * Int32(heads) + Int32(head)) * Int32(4))
                    w1 = contiguous.ld_shared_f32(
                        w_base + ((q_local0 + Int32(8)) * Int32(heads) + Int32(head)) * Int32(4)
                    )
                    for kv in cutlass.range_constexpr(_NUM_KV):
                        for reg in cutlass.range_constexpr(8):
                            acc[kv, reg] = Float32(
                                acc[kv, reg]
                                + attention_ops.fmax(score[kv, reg], Float32(0.0)) * (w0, w1)[(reg % 4) // 2]
                            )

                tile_base = (q_tile * Int32(output_num_k_tiles) + k_tile) * Int32(_BLOCK_Q * _BLOCK_K)
                for slot in cutlass.range_constexpr(2):
                    q_local = q_local0 + Int32(8 * slot)
                    if q_tile_base + q_local < valid_q_rows:
                        for kv in cutlass.range_constexpr(_NUM_KV):
                            for half in cutlass.range_constexpr(2):
                                reg = 4 * half + 2 * slot
                                k_local = warp_k * Int32(_NUM_KV * 16) + Int32(kv * 16 + half * 8) + lane_pair
                                st_global_v2_f32(
                                    get_ptr_as_int64(tile_logits, tile_base + q_local * Int32(_BLOCK_K) + k_local),
                                    Float32(acc[kv, reg] * scales[kv, half, 0]),
                                    Float32(acc[kv, reg + 1] * scales[kv, half, 1]),
                                )
                item = following


@lru_cache(maxsize=4)
def build_sweep_kernel(heads: int, ctas: int = SWEEP_CTAS) -> DSASweepLogitsKernel:
    return DSASweepLogitsKernel(heads=heads, ctas=ctas)
