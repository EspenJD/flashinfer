"""Index search for long prompts without a score buffer: sample, one sweep that keeps only candidates, exact selection.

1. Every 16th key of the live range is scored for all rows. The rank wanted (``_RANKS``) score of a row's sample is a cut
   that the row's top-k passes with a wide margin (128 of the 2,048 are expected in the sample).
2. ``DSAStreamKernel`` scores all live keys, straight from the pages of the index cache, and appends the scores at or
   above the cut to a short list per row.
3. The top-k of that list is the top-k of the row whenever the list holds at least top-k entries and did not overflow.

Scores have the same bits as ``DSAContiguousLogitsPrefillKernel``. A row that misses the condition is reported in
``counts`` (fewer than top-k, or more than the capacity) and must be searched again without a cut.
"""

from __future__ import annotations

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync

from b12x._lib.compile_plan import launch_triton
from b12x._lib.compiler import KernelCompileSpec, launch as b12x_launch, run_compiled
from b12x._lib.intrinsics.atomics import atomic_add_global_i32, atomic_add_shared_i32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_left_half_b16,
    ldmatrix_m8n8x4_right_half_b16,
    shared_ptr_to_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    st_global_u32,
    st_global_v2_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import mxfp8_mma_m16n8k32_f32_e4m3
from b12x._lib.utils.device import current_cuda_stream
from b12x.attention._shared.cute import copy as cute_copy
from b12x.attention._shared.cute import ops as attention_ops
from b12x.attention.dsa_indexer import contiguous_kernel as contiguous
from b12x.attention.dsa_indexer.sweep_kernel import (
    _BLOCK_K,
    _BLOCK_Q,
    _HEAD_DIM,
    _MAX_Q_TILES,
    _NUM_KV,
    _NUM_PAIRS,
    _Q_STAGE_BYTES,
    _THREADS,
    _WARPS_K,
    _next_live,
    _red_shared_max_s32,
    build_sweep_kernel,
    supports_sweep,
)
from b12x.attention.dsa_indexer.tiled_topk import _convert_to_uint32, _float_as_uint32, _smem_red_add

_PAGE = 64  # keys per index page; one page per key warp
_PAGES_PER_TILE = _BLOCK_K // _PAGE
_PAGE_BYTES = _PAGE * _HEAD_DIM
_SLOTS = 2  # key tiles in shared memory: the warps may be one tile apart
TOPK = 2048
CAPACITY = 5120  # candidates per row; about 3,300 are expected
# Sampled keys: one of every 16, or of every 32 when that would exceed the sample area, at a pseudo-random place in its
# group (a fixed place would see only some phases of repetitive text). The cut is the score of this rank in
# the sample. Expected rank of the last top-k entry: 128 and 64; the margin is 7 and 5 standard deviations.
SAMPLE_CAPACITY = 16384
_STEPS = (16, 32)
_RANKS = (205, 106)
NO_CUT_KEYS = 4096  # rows that see fewer keys keep all of them
STREAM_CTAS = 188  # one block per SM: queries and one key tile fill two thirds of the shared memory
_CUT_THREADS = 256
_CUT_BINS = 1024


@lru_cache(maxsize=4)
def _shared_storage_cls(heads: int):
    class SharedStorage:
        pass

    # The two large parts first: 99 KiB is the limit of a block and their alignment would waste the rest.
    SharedStorage.__annotations__ = {
        "k_perm": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _SLOTS * _BLOCK_K * _HEAD_DIM], 1024],
        "q_bytes": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _Q_STAGE_BYTES * heads], 1024],
        "full": cute.struct.MemRange[cutlass.Int64, _SLOTS],
        "free": cute.struct.MemRange[cutlass.Int64, _SLOTS],
        "widest": cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2], 16],
        "live": cute.struct.Align[cute.struct.MemRange[cutlass.Int32, _MAX_Q_TILES], 16],
        "w": cute.struct.Align[cute.struct.MemRange[cutlass.Float32, _BLOCK_Q * heads], 16],
        "cut": cute.struct.Align[cute.struct.MemRange[cutlass.Float32, _BLOCK_Q], 16],
        "end": cute.struct.Align[cute.struct.MemRange[cutlass.Int32, _BLOCK_Q], 16],
    }
    return cute.struct(SharedStorage)


class DSAStreamKernel:
    def __init__(self, *, heads: int, ctas: int = STREAM_CTAS):
        self.heads = int(heads)
        self.ctas = int(ctas)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        weights: cute.Tensor,
        page_rows: cute.Tensor,
        page_words: cute.Tensor,
        page_table: cute.Tensor,
        row_ends: cute.Tensor,
        cuts: cute.Tensor,
        counts: cute.Tensor,
        candidates: cute.Tensor,
        valid_q_rows: Int32,
        page_tiles: Int32,
        page_stride_words: Int32,
        capacity: Int32,
        stream: cuda.CUstream,
    ):
        tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            contiguous._make_contiguous_k_tma_source(page_rows),
            contiguous._make_contiguous_k_tma_smem_layout(_PAGE),
            (_PAGE, _HEAD_DIM),
            1,
        )
        self.kernel(
            q_u32,
            weights,
            tma_tensor_k,
            page_words,
            page_table,
            row_ends,
            cuts,
            counts,
            candidates,
            valid_q_rows,
            page_tiles,
            page_stride_words,
            capacity,
            tma_atom_k,
        ).launch(grid=(self.ctas, 1, 1), block=[_THREADS, 1, 1], stream=stream)

    @cute.jit
    def _pick(self, kept, slot: cutlass.Constexpr[int], bit: Int32) -> Float32:
        """kept[slot, bit] for a run-time ``bit``: registers cannot be indexed, so halve the choice four times."""
        half = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
        for index in cutlass.range_constexpr(8):
            half[index] = Float32(
                kept[slot, 2 * index + 1] if (bit & Int32(1)) != Int32(0) else kept[slot, 2 * index]
            )
        for level in cutlass.range_constexpr(1, 4):
            for index in cutlass.range_constexpr(8 >> level):
                half[index] = Float32(
                    half[2 * index + 1] if (bit & Int32(1 << level)) != Int32(0) else half[2 * index]
                )
        return Float32(half[0])

    @cute.jit
    def _stage_queries(
        self, q_u32: cute.Tensor, weights: cute.Tensor, q_base: Int32, s_w: cute.Tensor, q_tile_base: Int32,
        valid_q_rows: Int32, tx: Int32
    ):
        """Queries and head weights of one query tile to shared memory. All threads call this."""
        row_vecs = Int32(_HEAD_DIM // 16)
        stage_row = tx // Int32(8)
        stage_col = tx % Int32(8)
        q_row = q_tile_base + stage_row
        in_bounds = Int32(1) if q_row < valid_q_rows else Int32(0)
        stage_offset = contiguous._permuted_offset_128b(stage_row, stage_col, row_vecs) * Int32(16)
        for head in cutlass.range_constexpr(self.heads):
            contiguous.cp_async_128b_pred(
                q_base + Int32(head * _Q_STAGE_BYTES) + stage_offset,
                get_ptr_as_int64(
                    q_u32,
                    (q_row * Int32(self.heads) + Int32(head)) * Int32(_HEAD_DIM // 4) + stage_col * Int32(4),
                ),
                in_bounds,
            )
        cute.arch.cp_async_commit_group()
        w_linear = tx
        while w_linear < Int32(_BLOCK_Q * self.heads):
            w_row = q_tile_base + w_linear // Int32(self.heads)
            s_w[w_linear] = (
                Float32(weights[w_row, w_linear % Int32(self.heads)]) if w_row < valid_q_rows else Float32(0.0)
            )
            w_linear += Int32(_THREADS)
        cute.arch.cp_async_wait_group(0)

    @cute.jit
    def _load_scales(
        self, page_words: cute.Tensor, page_table: cute.Tensor, page_stride_words: Int32, live_pages: Int32,
        k_tile: Int32, warp_k: Int32, lane_pair: Int32, scales
    ):
        """The scales of the keys whose scores this lane will hold."""
        column = k_tile * Int32(_PAGES_PER_TILE) + warp_k
        page = Int32(page_table[column if column < live_pages else k_tile * Int32(_PAGES_PER_TILE)])
        # The cache is larger than a 32-bit index: 64-bit addresses from the first page.
        address = get_ptr_as_int64(
            page_words, Int64(page) * Int64(page_stride_words) + Int64(Int32(_PAGE_BYTES // 4) + lane_pair)
        )
        for kv in cutlass.range_constexpr(_NUM_KV):
            for half in cutlass.range_constexpr(2):
                even, odd = ld_global_nc_v2_u32(address + Int64(4 * (kv * 16 + half * 8)))
                scales[kv, half, 0] = u32_as_f32(even)
                scales[kv, half, 1] = u32_as_f32(odd)

    @cute.jit
    def _load_keys(self, slot_base: Int32, warp_k: Int32, lane: Int32, k_regs):
        """The 64 keys of this warp from shared memory to registers, in the operand order of the matrix unit."""
        row_vecs = Int32(_HEAD_DIM // 16)
        k_offset = contiguous._permuted_offset_128b(
            warp_k * Int32(_NUM_KV * 16) + Int32(8) * (lane // Int32(16)) + lane % Int32(8),
            (lane % Int32(16)) // Int32(8),
            row_vecs,
        )
        for pair in cutlass.range_constexpr(_NUM_PAIRS):
            k_cursor = k_offset
            for kv in cutlass.range_constexpr(_NUM_KV):
                address = contiguous._smem_addr_from_b128_offset(slot_base, k_cursor)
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

    @cute.jit
    def _score_tile(self, q_base: Int32, w_base: Int32, warp_q: Int32, lane: Int32, k_regs, score, acc):
        """acc = sum over heads of relu(query . key) * head weight, for 16 rows and 64 keys per warp."""
        unit_scale = Uint32(0x7F7F7F7F)
        row_vecs = Int32(_HEAD_DIM // 16)
        q_local0 = warp_q * Int32(16) + lane // Int32(4)
        for kv in cutlass.range_constexpr(_NUM_KV):
            for reg in cutlass.range_constexpr(8):
                acc[kv, reg] = Float32(0.0)
        # A loop, not unrolled: early loads of all heads would not fit the registers.
        head = Int32(0)
        while head < Int32(self.heads):
            for kv in cutlass.range_constexpr(_NUM_KV):
                for reg in cutlass.range_constexpr(8):
                    score[kv, reg] = Float32(0.0)
            for pair in cutlass.range_constexpr(_NUM_PAIRS):
                q_address = q_base + head * Int32(_Q_STAGE_BYTES) + contiguous._permuted_offset_128b(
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
            w0 = contiguous.ld_shared_f32(w_base + (q_local0 * Int32(self.heads) + head) * Int32(4))
            w1 = contiguous.ld_shared_f32(
                w_base + ((q_local0 + Int32(8)) * Int32(self.heads) + head) * Int32(4)
            )
            for kv in cutlass.range_constexpr(_NUM_KV):
                for reg in cutlass.range_constexpr(8):
                    acc[kv, reg] = Float32(
                        acc[kv, reg]
                        + attention_ops.fmax(score[kv, reg], Float32(0.0)) * (w0, w1)[(reg % 4) // 2]
                    )
            head = head + Int32(1)

    @cute.jit
    def _value(self, acc, scales, slot: cutlass.Constexpr[int], bit: cutlass.Constexpr[int]) -> Float32:
        """Final score ``bit`` of row ``q_local0 + 8 * slot``: key first_key + 8 * (bit // 2) + bit % 2."""
        return Float32(
            acc[bit // 4, 4 * ((bit // 2) % 2) + 2 * slot + bit % 2] * scales[bit // 4, (bit // 2) % 2, bit % 2]
        )

    @cute.jit
    def _load_key_tile(
        self, load_page, full, slot: Int32, page_table: cute.Tensor, k_tile: Int32, live_pages: Int32, page_tiles: Int32
    ):
        """Four pages of one key tile; a page behind the live range is replaced by the first one."""
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(full + slot, Int32(_BLOCK_K * _HEAD_DIM))
        first = Int32(page_table[k_tile * Int32(_PAGES_PER_TILE)])
        for part in cutlass.range_constexpr(_PAGES_PER_TILE):
            column = k_tile * Int32(_PAGES_PER_TILE) + Int32(part)
            page = first
            if column < live_pages:
                page = Int32(page_table[column])
            load_page(
                src_idx=page * page_tiles, dst_idx=slot * Int32(_PAGES_PER_TILE) + Int32(part), tma_bar_ptr=full + slot
            )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        weights: cute.Tensor,
        k_tma_tensor: cute.Tensor,
        page_words: cute.Tensor,
        page_table: cute.Tensor,
        row_ends: cute.Tensor,
        cuts: cute.Tensor,
        counts: cute.Tensor,
        candidates: cute.Tensor,
        valid_q_rows: Int32,
        page_tiles: Int32,
        page_stride_words: Int32,
        capacity: Int32,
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
        full = storage.full.data_ptr()
        free = storage.free.data_ptr()
        widest_addr = shared_ptr_to_u32(storage.widest.data_ptr())
        s_widest = storage.widest.get_tensor(cute.make_layout((2,), stride=(1,)))
        s_live = storage.live.get_tensor(cute.make_layout((_MAX_Q_TILES,), stride=(1,)))
        k_base = shared_ptr_to_u32(storage.k_perm.data_ptr())
        q_base = shared_ptr_to_u32(storage.q_bytes.data_ptr())
        w_base = shared_ptr_to_u32(storage.w.data_ptr())
        s_w = storage.w.get_tensor(cute.make_layout((_BLOCK_Q * heads,), stride=(1,)))
        s_cut = storage.cut.get_tensor(cute.make_layout((_BLOCK_Q,), stride=(1,)))
        s_end = storage.end.get_tensor(cute.make_layout((_BLOCK_Q,), stride=(1,)))
        s_k_bytes = storage.k_perm.get_tensor(cute.make_layout((_SLOTS * _BLOCK_K * _HEAD_DIM,), stride=(1,)))
        s_k_stage = cute.make_tensor(
            s_k_bytes.iterator,
            cute.tile_to_shape(
                contiguous._make_contiguous_k_tma_smem_layout(_PAGE), (_PAGE, _HEAD_DIM, _SLOTS * _PAGES_PER_TILE), (0, 1, 2)
            ),
        )
        load_page, _, _ = cute_copy.tma_get_copy_fn(
            tma_atom_k,
            0,
            cute.make_layout(1),
            cute.local_tile(k_tma_tensor, (_PAGE, _HEAD_DIM), (None, 0)),
            s_k_stage,
        )

        # Key tiles that each query tile can see, and the widest of them.
        if tx == Int32(0):
            for slot in cutlass.range_constexpr(_SLOTS):
                cute.arch.mbarrier_init(full + slot, Int32(1))
                cute.arch.mbarrier_init(free + slot, Int32(_THREADS // 32))
            s_widest[Int32(0)] = Int32(0)
            s_widest[Int32(1)] = Int32(0)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        num_q_tiles = (valid_q_rows + Int32(_BLOCK_Q - 1)) // Int32(_BLOCK_Q)
        visible = Int32(0)
        if tx < num_q_tiles:
            for row in cutlass.range_constexpr(_BLOCK_Q):
                q_row = tx * Int32(_BLOCK_Q) + Int32(row)
                if q_row < valid_q_rows:
                    row_end = Int32(row_ends[q_row])
                    if row_end > visible:
                        visible = row_end
            _red_shared_max_s32(widest_addr + Int32(4), (visible + Int32(_PAGE - 1)) // Int32(_PAGE))
            visible = (visible + Int32(_BLOCK_K - 1)) // Int32(_BLOCK_K)
            _red_shared_max_s32(widest_addr, visible)
        s_live[tx] = visible
        cute.arch.sync_threads()
        widest = Int32(s_widest[Int32(0)])
        live_pages = Int32(s_widest[Int32(1)])

        # An even share of the (query tile, key tile) rectangle, in query-major order.
        total = num_q_tiles * widest
        share = total // Int32(self.ctas)
        extra = total - share * Int32(self.ctas)
        first = cta * share + (cta if cta < extra else extra)
        last = first + share + (Int32(1) if cta < extra else Int32(0))

        if first < last:
            item = _next_live(first, last, widest, s_live)
            staged_q = Int32(-1)
            following = _next_live(item + Int32(1), last, widest, s_live)
            tile = Int32(0)  # tiles done by this warp; tile ``n`` uses slot ``n % 2``
            if warp_idx == Int32(0):
                cpasync.prefetch_descriptor(tma_atom_k)
                if item < last:
                    self._load_key_tile(
                        load_page, full, Int32(0), page_table, item - (item // widest) * widest, live_pages, page_tiles
                    )
                if following < last:
                    self._load_key_tile(
                        load_page,
                        full,
                        Int32(1),
                        page_table,
                        following - (following // widest) * widest,
                        live_pages,
                        page_tiles,
                    )

            k_regs = cute.make_rmem_tensor(
                cute.make_layout((_NUM_KV, _NUM_PAIRS, 4), stride=(4 * _NUM_PAIRS, 4, 1)), Uint32
            )
            score = cute.make_rmem_tensor(cute.make_layout((_NUM_KV, 8), stride=(8, 1)), Float32)
            acc = cute.make_rmem_tensor(cute.make_layout((_NUM_KV, 8), stride=(8, 1)), Float32)
            scales = cute.make_rmem_tensor(cute.make_layout((_NUM_KV, 2, 2), stride=(4, 2, 1)), Float32)
            lane_group = lane // Int32(4)
            lane_pair = Int32(2) * (lane % Int32(4))
            q_local0 = warp_q * Int32(16) + lane_group

            while item < last:
                q_tile = item // widest
                k_tile = item - q_tile * widest
                q_tile_base = q_tile * Int32(_BLOCK_Q)
                slot_k = tile & Int32(1)
                phase = (tile >> Int32(1)) & Int32(1)
                later = _next_live(following + Int32(1), last, widest, s_live) if following < last else last

                if q_tile != staged_q:
                    # Every warp is done with the old queries.
                    cute.arch.sync_threads()
                    self._stage_queries(q_u32, weights, q_base, s_w, q_tile_base, valid_q_rows, tx)
                    if tx < Int32(_BLOCK_Q):
                        cut_row = q_tile_base + tx
                        s_cut[tx] = Float32(cuts[cut_row]) if cut_row < valid_q_rows else Float32(0.0)
                        s_end[tx] = Int32(row_ends[cut_row]) if cut_row < valid_q_rows else Int32(0)
                    cute.arch.sync_threads()
                    staged_q = q_tile

                # The key tile moves to registers; its slot is free for the next one after the barrier.
                k_row_base = k_tile * Int32(_BLOCK_K) + warp_k * Int32(_PAGE)
                self._load_scales(page_words, page_table, page_stride_words, live_pages, k_tile, warp_k, lane_pair, scales)
                cute.arch.mbarrier_wait(full + slot_k, phase=phase)
                self._load_keys(k_base + slot_k * Int32(_BLOCK_K * _HEAD_DIM), warp_k, lane, k_regs)
                cute.arch.sync_warp()  # the reads of all lanes, then the arrival of one
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(free + slot_k)

                self._score_tile(q_base, w_base, warp_q, lane, k_regs, score, acc)

                # The slot is free long before; the tile after the next one has a whole matrix pass to arrive.
                if later < last and warp_idx == Int32(0):
                    cute.arch.mbarrier_wait(free + slot_k, phase=phase)
                    self._load_key_tile(
                        load_page, full, slot_k, page_table, later - (later // widest) * widest, live_pages, page_tiles
                    )

                # Keep what passes the row's cut. Four lanes share a row: one of them reserves room for all of them.
                kept = cute.make_rmem_tensor(cute.make_layout((2, 16), stride=(16, 1)), Float32)
                masks = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Uint32)
                first_key = k_row_base + lane_pair  # value ``bit`` belongs to key first_key + 8 * (bit // 2) + bit % 2
                for slot in cutlass.range_constexpr(2):
                    row_cut = Float32(s_cut[q_local0 + Int32(8 * slot)])
                    visible_keys = Int32(s_end[q_local0 + Int32(8 * slot)]) - first_key
                    mask = Uint32(0)
                    for bit in cutlass.range_constexpr(16):
                        value = self._value(acc, scales, slot, bit)
                        kept[slot, bit] = value
                        # `not below` keeps NaN, like the order of the selection.
                        mask = mask | (Uint32(0) if value < row_cut else Uint32(1 << bit))
                    if visible_keys < Int32(_PAGE):
                        if visible_keys <= Int32(0):
                            mask = Uint32(0)
                        else:
                            tail = visible_keys & Int32(7)
                            bits = (visible_keys >> Int32(3)) * Int32(2) + (tail if tail < Int32(2) else Int32(2))
                            mask = mask & ((Uint32(1) << Uint32(bits)) - Uint32(1))
                    masks[slot] = mask
                found = cute.arch.popc(masks[0]).to(Uint32) | (cute.arch.popc(masks[1]).to(Uint32) << Uint32(16))
                before = Uint32(0)
                group_found = found
                for other in cutlass.range_constexpr(1, 4):
                    peer = lane ^ Int32(other)
                    theirs = Uint32(cute.arch.shuffle_sync(found, peer))
                    group_found = group_found + theirs
                    if peer < lane:
                        before = before + theirs
                lane_slot = lane & Int32(3)
                mine = Int32(0)
                if lane_slot < Int32(2):
                    mine = Int32((group_found >> Uint32(lane_slot * Int32(16))) & Uint32(0xFFFF))
                base = Int32(0)
                if mine > Int32(0):
                    base = atomic_add_global_i32(
                        get_ptr_as_int64(counts, q_tile_base + q_local0 + Int32(8) * lane_slot), mine
                    )
                for slot in cutlass.range_constexpr(2):
                    at = Int32(cute.arch.shuffle_sync(base, (lane & Int32(28)) + Int32(slot)))
                    at = at + Int32((before >> Uint32(16 * slot)) & Uint32(0xFFFF))
                    mask = masks[slot]
                    row_ptr = get_ptr_as_int64(
                        candidates, Int64(q_tile_base + q_local0 + Int32(8 * slot)) * Int64(capacity * Int32(2))
                    )
                    # A full list takes no more entries; its count tells the repair kernel.
                    # Few lanes hold more than a handful, so walk the set bits.
                    while mask != Uint32(0):
                        bit = cute.arch.popc(~mask & (mask - Uint32(1))).to(Int32)
                        mask = mask & (mask - Uint32(1))
                        if at < capacity:
                            st_global_v2_u32(
                                row_ptr + Int64(at) * Int64(8),
                                _float_as_uint32(self._pick(kept, slot, bit)),
                                Uint32(first_key + ((bit >> Int32(1)) << Int32(3)) + (bit & Int32(1))),
                            )
                        at = at + Int32(1)
                item = following
                following = later
                tile = tile + Int32(1)


@cute.jit
def _find_bin(s_hist: cute.Tensor, lane: Int32, base: Int32, need: Int32, step: cutlass.Constexpr[int]):
    """The highest of 32 bins (or groups of ``step`` bins) at which the count from above reaches ``need``.

    Returns the bin, how many of its entries are needed, and how many it has. One warp calls this.
    """
    here = Int32(0)
    for index in cutlass.range_constexpr(int(step)):
        here = here + Int32(s_hist[base + lane * Int32(int(step)) + Int32(index)])
    total = here
    for shift in cutlass.range_constexpr(5):
        distance = Int32(1 << shift)
        source = lane + distance
        above = Int32(cute.arch.shuffle_sync(total, source if source < Int32(32) else Int32(31)))
        if source < Int32(32):
            total = total + above
    reached = cute.arch.vote_ballot_sync(total >= need).to(Uint32)
    index = Int32(cute.arch.popc(reached)) - Int32(1)
    above = Int32(cute.arch.shuffle_sync(total - here, index))
    return index, need - above, Int32(cute.arch.shuffle_sync(here, index))


class DSACutKernel:
    """Per row: a score that the wanted number of sampled keys reach, rounded down to 20 leading bits."""

    @cute.jit
    def __call__(
        self,
        tile_scores: cute.Tensor,
        row_ends: cute.Tensor,
        sample_ends: cute.Tensor,
        active_width: cute.Tensor,
        cuts: cute.Tensor,
        counts: cute.Tensor,
        num_rows: Int32,
        num_k_tiles: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(tile_scores, row_ends, sample_ends, active_width, cuts, counts, num_k_tiles).launch(
            grid=(num_rows, 1, 1), block=[_CUT_THREADS, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        tile_scores: cute.Tensor,
        row_ends: cute.Tensor,
        sample_ends: cute.Tensor,
        active_width: cute.Tensor,
        cuts: cute.Tensor,
        counts: cute.Tensor,
        num_k_tiles: Int32,
    ):
        tx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        s_hist = smem.allocate_tensor(Int32, cute.make_layout((_CUT_BINS,), stride=(1,)), byte_alignment=16)
        s_bins = smem.allocate_tensor(Int32, cute.make_layout((2,), stride=(1,)), byte_alignment=16)
        hist_base = shared_ptr_to_u32(s_hist.iterator)
        end = Int32(row_ends[row])
        if tx == Int32(0):
            counts[row] = Int32(0)
        if end <= Int32(NO_CUT_KEYS):
            if tx == Int32(0):
                cuts[row] = Float32(float("-inf"))
        else:
            samples = Int32(sample_ends[row])
            row_base = Int64((row // Int32(_BLOCK_Q)) * num_k_tiles) * Int64(_BLOCK_Q * _BLOCK_K) + Int64(
                (row % Int32(_BLOCK_Q)) * Int32(_BLOCK_K)
            )
            need = Int32(_RANKS[0]) if Int32(active_width[0]) <= Int32(_STEPS[0] * SAMPLE_CAPACITY) else Int32(_RANKS[1])
            prefix = Uint32(0)
            for level in cutlass.range_constexpr(2):
                for index in cutlass.range_constexpr(_CUT_BINS // _CUT_THREADS):
                    s_hist[tx + Int32(index * _CUT_THREADS)] = Int32(0)
                cute.arch.sync_threads()
                sample = Int32(tx)
                while sample < samples:
                    key = _convert_to_uint32(
                        Float32(
                            tile_scores[
                                row_base
                                + Int64(sample // Int32(_BLOCK_K)) * Int64(_BLOCK_Q * _BLOCK_K)
                                + Int64(sample % Int32(_BLOCK_K))
                            ]
                        )
                    )
                    if cutlass.const_expr(level == 0):
                        _smem_red_add(hist_base, Int32(key >> Uint32(22)), Int32(1))
                    else:
                        if (key >> Uint32(22)) == prefix:
                            _smem_red_add(hist_base, Int32((key >> Uint32(12)) & Uint32(1023)), Int32(1))
                    sample += Int32(_CUT_THREADS)
                cute.arch.sync_threads()
                if tx < Int32(32):
                    group, need, _ = _find_bin(s_hist, tx, Int32(0), need, 32)
                    found, need, _ = _find_bin(s_hist, tx, group * Int32(32), need, 1)
                    if tx == Int32(0):
                        s_bins[Int32(level)] = group * Int32(32) + found
                cute.arch.sync_threads()
                if cutlass.const_expr(level == 0):
                    prefix = Uint32(s_bins[Int32(0)])
            if tx == Int32(0):
                key = (prefix << Uint32(22)) | (Uint32(s_bins[Int32(1)]) << Uint32(12))
                bits = key & Uint32(0x7FFFFFFF)
                if (key & Uint32(0x80000000)) == Uint32(0):
                    bits = ~key
                st_global_u32(get_ptr_as_int64(cuts, row), bits)


_OUT_UNROLL = 4
_SELECT_LEVELS = ((22, 10), (12, 10), (2, 10), (0, 2))  # shift and width of the digits, highest first


class DSACandidateTopkKernel:
    """Exact top-k of each row's candidates, smaller position first on equal scores; unordered output, padded with -1."""

    def __init__(self, *, topk: int, capacity: int):
        if capacity % 2:
            raise ValueError("candidates are read in pairs, so the capacity must be even")
        self.topk = int(topk)
        self.capacity = int(capacity)

    @cute.jit
    def __call__(
        self,
        candidates: cute.Tensor,
        counts: cute.Tensor,
        out_values: cute.Tensor,
        out_indices: cute.Tensor,
        num_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(candidates, counts, out_values, out_indices).launch(
            grid=(num_rows, 1, 1), block=[_CUT_THREADS, 1, 1], stream=stream
        )

    @cute.jit
    def _pivot(
        self,
        s_keys: cute.Tensor,
        s_hist: cute.Tensor,
        s_state: cute.Tensor,
        hist_base: Int32,
        candidates: cute.Tensor,
        row_base: Int64,
        tx: Int32,
        count: Int32,
        need: Int32,
        ties_of: Uint32,
        positions: cutlass.Constexpr[bool],
    ):
        """The key at rank ``need`` from the top. With ``positions`` the keys are the positions of equal scores."""
        prefix = Uint32(0)
        for level in cutlass.range_constexpr(len(_SELECT_LEVELS)):
            shift, width = _SELECT_LEVELS[level]
            for index in cutlass.range_constexpr(_CUT_BINS // _CUT_THREADS):
                s_hist[tx + Int32(index * _CUT_THREADS)] = Int32(0)
            cute.arch.sync_threads()
            entry = Int32(tx)
            while entry < count:
                key = Uint32(s_keys[entry])
                live = Int32(1)
                if cutlass.const_expr(positions):
                    if key != ties_of:
                        live = Int32(0)
                    else:
                        _, position = ld_global_nc_v2_u32(
                            get_ptr_as_int64(candidates, row_base + Int64(entry) * Int64(2))
                        )
                        key = Uint32(0x7FFFFFFF) - position
                if cutlass.const_expr(level > 0):
                    if (key >> Uint32(shift + width if level else 31)) != prefix:
                        live = Int32(0)
                if live != Int32(0):
                    _smem_red_add(hist_base, Int32((key >> Uint32(shift)) & Uint32((1 << width) - 1)), Int32(1))
                entry += Int32(_CUT_THREADS)
            cute.arch.sync_threads()
            if tx < Int32(32):
                group, need, _ = _find_bin(s_hist, tx, Int32(0), need, 32)
                found, need, here = _find_bin(s_hist, tx, group * Int32(32), need, 1)
                if tx == Int32(0):
                    s_state[Int32(0)] = Int32((prefix << Uint32(width)) | Uint32(group * Int32(32) + found))
                    s_state[Int32(1)] = need
                    s_state[Int32(2)] = here
            cute.arch.sync_threads()
            prefix = Uint32(s_state[Int32(0)])
        return prefix, Int32(s_state[Int32(1)]), Int32(s_state[Int32(2)])

    @cute.kernel
    def kernel(self, candidates: cute.Tensor, counts: cute.Tensor, out_values: cute.Tensor, out_indices: cute.Tensor):
        tx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        s_keys = smem.allocate_tensor(Uint32, cute.make_layout((self.capacity,), stride=(1,)), byte_alignment=16)
        s_hist = smem.allocate_tensor(Int32, cute.make_layout((_CUT_BINS,), stride=(1,)), byte_alignment=16)
        s_state = smem.allocate_tensor(Int32, cute.make_layout((4,), stride=(1,)), byte_alignment=16)
        hist_base = shared_ptr_to_u32(s_hist.iterator)
        used_ptr = shared_ptr_to_u32(s_state.iterator) + Int32(12)
        row_base = Int64(row) * Int64(2 * self.capacity)
        out_base = Int64(row) * Int64(self.topk)
        count = Int32(counts[row])
        if count > Int32(self.capacity):
            count = Int32(self.capacity)
        # Two entries per load, four loads in flight.
        entry = Int32(tx) * Int32(2)
        pairs = cute.make_rmem_tensor(cute.make_layout((4, 2), stride=(2, 1)), Uint32)
        while entry < count:
            for load in cutlass.range_constexpr(4):
                at = entry + Int32(2 * _CUT_THREADS * load)
                if at < count:
                    pairs[load, 0], _, pairs[load, 1], _ = ld_global_nc_v4_u32(
                        get_ptr_as_int64(candidates, row_base + Int64(at) * Int64(2))
                    )
            for load in cutlass.range_constexpr(4):
                for index in cutlass.range_constexpr(2):
                    at = entry + Int32(2 * _CUT_THREADS * load + index)
                    if at < count:
                        s_keys[at] = _convert_to_uint32(u32_as_f32(pairs[load, index]))
            entry += Int32(8 * _CUT_THREADS)
        if tx == Int32(0):
            s_state[Int32(3)] = Int32(0)
        cute.arch.sync_threads()

        # Everything above `pivot` is in, and of the entries equal to it those at or before position `last_tie`.
        pivot = Uint32(0)
        last_tie = Uint32(0x7FFFFFFF)
        if count > Int32(self.topk):
            pivot, need, ties = self._pivot(
                s_keys, s_hist, s_state, hist_base, candidates, row_base, tx, count, Int32(self.topk), Uint32(0), False
            )
            if ties > need:
                tie_key, _, _ = self._pivot(
                    s_keys, s_hist, s_state, hist_base, candidates, row_base, tx, count, need, pivot, True
                )
                last_tie = Uint32(0x7FFFFFFF) - tie_key

        lane = tx % Int32(32)
        warp_first = tx - lane
        score_bits = cute.make_rmem_tensor(cute.make_layout((_OUT_UNROLL,), stride=(1,)), Uint32)
        position = cute.make_rmem_tensor(cute.make_layout((_OUT_UNROLL,), stride=(1,)), Uint32)
        takes = cute.make_rmem_tensor(cute.make_layout((_OUT_UNROLL,), stride=(1,)), Int32)
        masks = cute.make_rmem_tensor(cute.make_layout((_OUT_UNROLL,), stride=(1,)), Uint32)
        while warp_first < count:
            for part in cutlass.range_constexpr(_OUT_UNROLL):
                entry = warp_first + lane + Int32(part * _CUT_THREADS)
                take = Int32(0)
                if entry < count:
                    key = Uint32(s_keys[entry])
                    if key >= pivot:
                        take = Int32(1) if key > pivot else Int32(2)
                takes[part] = take
                if take != Int32(0):
                    score_bits[part], position[part] = ld_global_nc_v2_u32(
                        get_ptr_as_int64(candidates, row_base + Int64(entry) * Int64(2))
                    )
            total = Int32(0)
            for part in cutlass.range_constexpr(_OUT_UNROLL):
                take = takes[part]
                if take == Int32(2):
                    if position[part] > last_tie:
                        take = Int32(0)
                takes[part] = take
                masks[part] = cute.arch.vote_ballot_sync(take != Int32(0)).to(Uint32)
                total = total + Int32(cute.arch.popc(masks[part]))
            base = Int32(0)
            if lane == Int32(0):
                base = atomic_add_shared_i32(used_ptr, total)
            base = Int32(cute.arch.shuffle_sync(base, Int32(0)))
            below = (Uint32(1) << Uint32(lane)) - Uint32(1)
            for part in cutlass.range_constexpr(_OUT_UNROLL):
                if takes[part] != Int32(0):
                    at = out_base + Int64(base + Int32(cute.arch.popc(masks[part] & below)))
                    st_global_u32(get_ptr_as_int64(out_values, at), score_bits[part])
                    st_global_u32(get_ptr_as_int64(out_indices, at), position[part])
                base = base + Int32(cute.arch.popc(masks[part]))
            warp_first += Int32(_OUT_UNROLL * _CUT_THREADS)
        entry = Int32(tx)
        while entry < Int32(self.topk):
            if entry >= count:
                out_values[out_base + Int64(entry)] = Float32(float("-inf"))
                out_indices[out_base + Int64(entry)] = Int32(-1)
            entry += Int32(_CUT_THREADS)


_REPAIR_BINS = 256
_REPAIR_LEVELS = 4  # 8 bits of the score per pass


@lru_cache(maxsize=4)
def _repair_storage_cls(heads: int):
    class SharedStorage:
        pass

    rows = {name: cute.struct.MemRange[kind, _BLOCK_Q] for name, kind in _REPAIR_ROWS}
    SharedStorage.__annotations__ = {
        "k_perm": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _BLOCK_K * _HEAD_DIM], 1024],
        "q_bytes": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _Q_STAGE_BYTES * heads], 1024],
        "hist": cute.struct.Align[cute.struct.MemRange[cutlass.Int32, _BLOCK_Q * _REPAIR_BINS], 16],
        "full": cute.struct.MemRange[cutlass.Int64, 1],
        "w": cute.struct.Align[cute.struct.MemRange[cutlass.Float32, _BLOCK_Q * heads], 16],
        "facts": cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2], 16],
        **rows,
    }
    return cute.struct(SharedStorage)


# Per row: live keys (0 = nothing to repair), key prefix found so far, entries still wanted from that prefix, entries at or
# above it, equal entries seen in earlier key tiles.
_REPAIR_ROWS = (
    ("end", cutlass.Int32),
    ("prefix", cutlass.Uint32),
    ("need", cutlass.Int32),
    ("have", cutlass.Int32),
    ("ties", cutlass.Int32),
)


class DSARepairKernel(DSAStreamKernel):
    """Rebuild the candidate lists that came out too short or too long: the sampled cut missed.

    One block per query tile; without such a row it ends after reading 32 counts. Otherwise it scores the tile again as
    often as needed: 8 bits of the k-th best score per pass until the entries at or above it fit the list, then one pass
    that writes them. Equal scores that do not fit are taken in key order, so the later selection stays exact.
    """

    def __init__(self, *, heads: int, topk: int, capacity: int):
        super().__init__(heads=heads)
        if capacity < topk + _BLOCK_K - 1:
            raise ValueError(f"a rebuilt list can hold {topk + _BLOCK_K - 1} entries, got capacity {capacity}")
        self.topk = int(topk)
        self.capacity = int(capacity)

    @cute.jit
    def __call__(
        self,
        q_u32: cute.Tensor,
        weights: cute.Tensor,
        page_rows: cute.Tensor,
        page_words: cute.Tensor,
        page_table: cute.Tensor,
        row_ends: cute.Tensor,
        counts: cute.Tensor,
        candidates: cute.Tensor,
        valid_q_rows: Int32,
        page_tiles: Int32,
        page_stride_words: Int32,
        missed: cute.Tensor,
        stream: cuda.CUstream,
    ):
        tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            contiguous._make_contiguous_k_tma_source(page_rows),
            contiguous._make_contiguous_k_tma_smem_layout(_PAGE),
            (_PAGE, _HEAD_DIM),
            1,
        )
        self.kernel(
            q_u32,
            weights,
            tma_tensor_k,
            page_words,
            page_table,
            row_ends,
            counts,
            candidates,
            missed,
            valid_q_rows,
            page_tiles,
            page_stride_words,
            tma_atom_k,
        ).launch(
            grid=((valid_q_rows + Int32(_BLOCK_Q - 1)) // Int32(_BLOCK_Q), 1, 1), block=[_THREADS, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q_u32: cute.Tensor,
        weights: cute.Tensor,
        k_tma_tensor: cute.Tensor,
        page_words: cute.Tensor,
        page_table: cute.Tensor,
        row_ends: cute.Tensor,
        counts: cute.Tensor,
        candidates: cute.Tensor,
        missed: cute.Tensor,
        valid_q_rows: Int32,
        page_tiles: Int32,
        page_stride_words: Int32,
        tma_atom_k: cute.CopyAtom,
    ):
        tx, _, _ = cute.arch.thread_idx()
        q_tile, _, _ = cute.arch.block_idx()
        lane = tx % Int32(32)
        warp_idx = tx // Int32(32)
        warp_k = warp_idx % Int32(_WARPS_K)
        warp_q = warp_idx // Int32(_WARPS_K)
        lane_pair = Int32(2) * (lane % Int32(4))
        q_local0 = warp_q * Int32(16) + lane // Int32(4)
        q_tile_base = q_tile * Int32(_BLOCK_Q)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(_repair_storage_cls(self.heads))
        full = storage.full.data_ptr()
        k_base = shared_ptr_to_u32(storage.k_perm.data_ptr())
        q_base = shared_ptr_to_u32(storage.q_bytes.data_ptr())
        w_base = shared_ptr_to_u32(storage.w.data_ptr())
        hist_base = shared_ptr_to_u32(storage.hist.data_ptr())
        facts_base = shared_ptr_to_u32(storage.facts.data_ptr())
        ties_base = shared_ptr_to_u32(storage.ties.data_ptr())
        s_w = storage.w.get_tensor(cute.make_layout((_BLOCK_Q * self.heads,), stride=(1,)))
        s_hist = storage.hist.get_tensor(cute.make_layout((_BLOCK_Q * _REPAIR_BINS,), stride=(1,)))
        s_facts = storage.facts.get_tensor(cute.make_layout((2,), stride=(1,)))
        s_end = storage.end.get_tensor(cute.make_layout((_BLOCK_Q,), stride=(1,)))
        s_prefix = storage.prefix.get_tensor(cute.make_layout((_BLOCK_Q,), stride=(1,)))
        s_need = storage.need.get_tensor(cute.make_layout((_BLOCK_Q,), stride=(1,)))
        s_have = storage.have.get_tensor(cute.make_layout((_BLOCK_Q,), stride=(1,)))
        s_ties = storage.ties.get_tensor(cute.make_layout((_BLOCK_Q,), stride=(1,)))

        if tx == Int32(0):
            s_facts[Int32(0)] = Int32(0)
            cute.arch.mbarrier_init(full, Int32(1))
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if tx < Int32(_BLOCK_Q):
            q_row = q_tile_base + tx
            end = Int32(0)
            if q_row < valid_q_rows:
                live = Int32(row_ends[q_row])
                count = Int32(counts[q_row])
                wanted = live if live < Int32(self.topk) else Int32(self.topk)
                if count < wanted or count > Int32(self.capacity):
                    end = live
                    counts[q_row] = Int32(0)
                    atomic_add_global_i32(
                        get_ptr_as_int64(missed, Int32(0) if count < wanted else Int32(1)), Int32(1)
                    )
            s_end[tx] = end
            s_prefix[tx] = Uint32(0)
            s_need[tx] = Int32(self.topk) if end > Int32(self.topk) else end
            s_ties[tx] = Int32(0)
            s_have[tx] = Int32(0)
            _red_shared_max_s32(facts_base, end)
        cute.arch.sync_threads()
        longest = Int32(s_facts[Int32(0)])
        if longest > Int32(0):
            s_k_bytes = storage.k_perm.get_tensor(cute.make_layout((_BLOCK_K * _HEAD_DIM,), stride=(1,)))
            s_k_stage = cute.make_tensor(
                s_k_bytes.iterator,
                cute.tile_to_shape(
                    contiguous._make_contiguous_k_tma_smem_layout(_PAGE), (_PAGE, _HEAD_DIM, _PAGES_PER_TILE), (0, 1, 2)
                ),
            )
            load_page, _, _ = cute_copy.tma_get_copy_fn(
                tma_atom_k,
                0,
                cute.make_layout(1),
                cute.local_tile(k_tma_tensor, (_PAGE, _HEAD_DIM), (None, 0)),
                s_k_stage,
            )
            live_pages = (longest + Int32(_PAGE - 1)) // Int32(_PAGE)
            k_tiles = (longest + Int32(_BLOCK_K - 1)) // Int32(_BLOCK_K)
            self._stage_queries(q_u32, weights, q_base, s_w, q_tile_base, valid_q_rows, tx)
            cute.arch.sync_threads()
            k_regs = cute.make_rmem_tensor(
                cute.make_layout((_NUM_KV, _NUM_PAIRS, 4), stride=(4 * _NUM_PAIRS, 4, 1)), Uint32
            )
            score = cute.make_rmem_tensor(cute.make_layout((_NUM_KV, 8), stride=(8, 1)), Float32)
            acc = cute.make_rmem_tensor(cute.make_layout((_NUM_KV, 8), stride=(8, 1)), Float32)
            scales = cute.make_rmem_tensor(cute.make_layout((_NUM_KV, 2, 2), stride=(4, 2, 1)), Float32)
            phase = Int32(0)
            level = Int32(0)  # known bits of every prefix / 8
            writing = Int32(0)
            running = Int32(1)
            while running != Int32(0):
                index = Int32(tx)
                while index < Int32(_BLOCK_Q * _REPAIR_BINS):
                    s_hist[index] = Int32(0)
                    index += Int32(_THREADS)
                cute.arch.sync_threads()
                shift = Uint32(32) - Uint32(8) * Uint32(level)
                k_tile = Int32(0)
                while k_tile < k_tiles:
                    if warp_idx == Int32(0):
                        self._load_key_tile(load_page, full, Int32(0), page_table, k_tile, live_pages, page_tiles)
                    self._load_scales(
                        page_words, page_table, page_stride_words, live_pages, k_tile, warp_k, lane_pair, scales
                    )
                    cute.arch.mbarrier_wait(full, phase=phase)
                    phase = phase ^ Int32(1)
                    self._load_keys(k_base, warp_k, lane, k_regs)
                    self._score_tile(q_base, w_base, warp_q, lane, k_regs, score, acc)
                    first_key = k_tile * Int32(_BLOCK_K) + warp_k * Int32(_PAGE) + lane_pair
                    for slot in cutlass.range_constexpr(2):
                        q_local = q_local0 + Int32(8 * slot)
                        end = Int32(s_end[q_local])
                        prefix = Uint32(s_prefix[q_local])
                        # All ties of a key tile or none: the first `need` ones by position are always among them.
                        take_ties = Int32(1)
                        if Int32(s_have[q_local]) > Int32(self.capacity) and Int32(s_ties[q_local]) >= Int32(s_need[q_local]):
                            take_ties = Int32(0)
                        if writing != Int32(0):
                            cute.arch.sync_threads()
                        for bit in cutlass.range_constexpr(16):
                            position = first_key + Int32(8 * (bit // 2) + bit % 2)
                            if position < end:
                                value = self._value(acc, scales, slot, bit)
                                key = _convert_to_uint32(value)
                                top = Uint32(0)
                                if level > Int32(0):
                                    top = key >> shift
                                if writing == Int32(0):
                                    if top == prefix:
                                        _smem_red_add(
                                            hist_base,
                                            q_local * Int32(_REPAIR_BINS)
                                            + Int32((key >> (shift - Uint32(8))) & Uint32(_REPAIR_BINS - 1)),
                                            Int32(1),
                                        )
                                else:
                                    take = top > prefix
                                    if top == prefix:
                                        _smem_red_add(ties_base, q_local, Int32(1))
                                        take = take_ties != Int32(0)
                                    if take:
                                        entry = atomic_add_global_i32(
                                            get_ptr_as_int64(counts, q_tile_base + q_local), Int32(1)
                                        )
                                        st_global_v2_u32(
                                            get_ptr_as_int64(
                                                candidates,
                                                Int64(q_tile_base + q_local) * Int64(2 * self.capacity)
                                                + Int64(entry) * Int64(2),
                                            ),
                                            _float_as_uint32(value),
                                            Uint32(position),
                                        )
                        if writing != Int32(0):
                            cute.arch.sync_threads()
                    cute.arch.sync_threads()
                    k_tile += Int32(1)

                if writing != Int32(0):
                    running = Int32(0)
                else:
                    level = level + Int32(1)
                    if tx == Int32(0):
                        s_facts[Int32(1)] = Int32(0)
                    cute.arch.sync_threads()
                    if tx < Int32(_BLOCK_Q):
                        if Int32(s_end[tx]) > Int32(0):
                            need = Int32(s_need[tx])
                            found = Int32(_REPAIR_BINS)
                            here = Int32(0)
                            left = need
                            while left > Int32(0):
                                need = left
                                found = found - Int32(1)
                                here = Int32(s_hist[tx * Int32(_REPAIR_BINS) + found])
                                left = left - here
                            wanted = Int32(self.topk) if Int32(s_end[tx]) > Int32(self.topk) else Int32(s_end[tx])
                            have = wanted - need + here
                            s_prefix[tx] = (Uint32(s_prefix[tx]) << Uint32(8)) | Uint32(found)
                            s_need[tx] = need
                            s_have[tx] = have
                            if have > Int32(self.capacity):
                                _red_shared_max_s32(facts_base + Int32(4), Int32(1))
                    cute.arch.sync_threads()
                    if Int32(s_facts[Int32(1)]) == Int32(0) or level == Int32(_REPAIR_LEVELS):
                        writing = Int32(1)
                    cute.arch.sync_threads()


@lru_cache(maxsize=4)
def build_repair_kernel(heads: int, topk: int, capacity: int) -> DSARepairKernel:
    return DSARepairKernel(heads=heads, topk=topk, capacity=capacity)


@lru_cache(maxsize=4)
def build_candidate_topk_kernel(topk: int, capacity: int) -> DSACandidateTopkKernel:
    return DSACandidateTopkKernel(topk=topk, capacity=capacity)


@lru_cache(maxsize=4)
def build_stream_kernel(heads: int, ctas: int = STREAM_CTAS) -> DSAStreamKernel:
    return DSAStreamKernel(heads=heads, ctas=ctas)


@lru_cache(maxsize=4)
def build_cut_kernel() -> DSACutKernel:
    return DSACutKernel()


def _launch(name, kernel, facts, args, launchers=None, sink=None):
    if launchers is not None:
        return run_compiled(launchers[name], args)
    compiled = b12x_launch(
        kernel,
        compile_spec=KernelCompileSpec.from_facts(f"attention.indexer.{name}", 1, *facts),
        compile_args=args,
        runtime_args=args,
    )
    if sink is not None:
        sink["stream", name] = compiled


@triton.jit
def _sample_place(group, step):
    """Pseudo-random place of the sampled key in its group of ``step`` keys."""
    x = group.to(tl.uint32) * 0x9E3779B1
    x = (x ^ (x >> 15)) * 0x85EBCA77
    x = (x ^ (x >> 13)) * 0xC2B2AE3D
    return ((x >> 16) & (step - 1).to(tl.uint32)).to(tl.int32)


@triton.jit
def _sample_keys_kernel(
    index_k_cache,
    page_table,
    row_lengths,
    active_width,
    sample_keys,
    sample_scales,
    sample_ends,
    row_ends,
    num_rows,
    page_stride,
    BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
    PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STEP0: tl.constexpr,
    STEP1: tl.constexpr,
):
    """Copy one live key of every ``step`` and its scale; count the sampled and the live keys that each row may see."""
    pid = tl.program_id(0)
    bound = tl.load(active_width)
    step = tl.where(bound <= STEP0 * CAPACITY, STEP0, STEP1)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    in_rows = index < num_rows
    ends = tl.minimum(tl.load(row_lengths + index, mask=in_rows, other=0), bound)
    tl.store(row_ends + index, ends, mask=in_rows)
    whole = ends // step
    partial = _sample_place(whole, step) < ends - whole * step
    tl.store(sample_ends + index, whole + partial.to(tl.int32), mask=in_rows)
    position = index * step + _sample_place(index, step)
    live = (index < CAPACITY) & (position < bound)
    if pid * BLOCK * step < bound:
        page = tl.load(page_table + position // PAGE, mask=live, other=-1)
        live = live & (page >= 0)
        base = page.to(tl.int64) * page_stride
        slot = position % PAGE
        column = tl.arange(0, HEAD_DIM)
        keys = tl.load(index_k_cache + (base + slot * HEAD_DIM)[:, None] + column[None, :], mask=live[:, None], other=0)
        tl.store(sample_keys + (index * HEAD_DIM)[:, None] + column[None, :], keys, mask=live[:, None])
        part = tl.arange(0, 4)
        scale = tl.load(
            index_k_cache + (base + PAGE * HEAD_DIM + slot * 4)[:, None] + part[None, :], mask=live[:, None], other=0
        )
        tl.store(sample_scales + (index * 4)[:, None] + part[None, :], scale, mask=live[:, None])


def run_sample_keys_kernel(
    *, index_k_cache, page_table, row_lengths, active_width, sample_keys, sample_scales, sample_ends, row_ends,
    launchers=None, sink=None
):
    block = 32
    rows = int(row_lengths.shape[0])
    grid = (triton.cdiv(max(SAMPLE_CAPACITY, rows), block), 1, 1)
    args = (
        index_k_cache, page_table, row_lengths, active_width, sample_keys, sample_scales, sample_ends, row_ends, rows,
        int(index_k_cache.stride(0)), block, SAMPLE_CAPACITY, _PAGE, _HEAD_DIM, *_STEPS,
    )
    if launchers is not None:
        launchers["sample_keys"][grid](*args)
        return
    compiled = launch_triton(_sample_keys_kernel, grid, *args, num_warps=4)
    if sink is not None:
        sink["stream", "sample_keys"] = compiled


def run_sample_scores_kernel(*, q_fp8, weights, sample_keys, sample_scales, sample_ends, tile_scores, **launch):
    """Scores of the sampled keys in the scorer's tile layout, ``SAMPLE_CAPACITY / 256`` key tiles per query tile."""
    to = contiguous._to_kernel_tensor
    ends = to(sample_ends, cutlass.Int32, assumed_align=4)
    scores = to(tile_scores.reshape(-1), cutlass.Float32, assumed_align=4)
    heads = int(q_fp8.shape[1])
    args = (
        to(contiguous._view_last_dim_as_u32(q_fp8.contiguous().view(torch.uint8)), cutlass.Uint32),
        to(weights.contiguous(), cutlass.Float32, assumed_align=4),
        to(sample_keys, cutlass.Uint8),
        ends,
        to(sample_scales, cutlass.Float32, assumed_align=4),
        ends,
        ends,
        scores,
        scores,
        scores,
        int(q_fp8.shape[0]),
        SAMPLE_CAPACITY,
        Int32(0),
        Int32(0),
        Int32(SAMPLE_CAPACITY // _BLOCK_K),
        0,
        current_cuda_stream(),
    )
    _launch("sample_scores", build_sweep_kernel(heads), (("heads", heads),), args, **launch)


def run_cut_kernel(*, tile_scores, row_ends, sample_ends, active_width, cuts, counts, **launch):
    to = contiguous._to_kernel_tensor
    args = (
        to(tile_scores.reshape(-1), cutlass.Float32, assumed_align=4),
        to(row_ends, cutlass.Int32, assumed_align=4),
        to(sample_ends, cutlass.Int32, assumed_align=4),
        to(active_width, cutlass.Int32, assumed_align=4),
        to(cuts, cutlass.Float32, assumed_align=4),
        to(counts, cutlass.Int32, assumed_align=4),
        int(row_ends.shape[0]),
        SAMPLE_CAPACITY // _BLOCK_K,
        current_cuda_stream(),
    )
    _launch("cut", build_cut_kernel(), (("steps", _STEPS), ("ranks", _RANKS), ("samples", SAMPLE_CAPACITY)), args, **launch)


def run_stream_kernel(
    *, q_fp8, weights, index_k_cache, page_table, row_ends, counts, candidates, cuts=None, repair: bool = False, missed=None,
    ctas: int = STREAM_CTAS, **launch
):
    """Append (score, key position) to the row's candidates for every score at or above the row's cut.

    ``candidates`` is uint32 ``(rows, capacity, 2)``; ``counts`` must be zero before. With ``repair`` the lists of a
    finished run are checked and the ones that are too short or too long are built again; ``missed`` counts both kinds.
    """
    to = contiguous._to_kernel_tensor
    rows, heads = int(q_fp8.shape[0]), int(q_fp8.shape[1])
    stride = int(index_k_cache.stride(0))
    if stride % _PAGE_BYTES:
        raise ValueError(f"index pages must lie a multiple of {_PAGE_BYTES} bytes apart, got {stride}")
    if rows > _MAX_Q_TILES * _BLOCK_Q:
        raise ValueError(f"at most {_MAX_Q_TILES * _BLOCK_Q} rows, got {rows}")
    pages = int(index_k_cache.shape[0])
    keys = index_k_cache.as_strided(((pages - 1) * (stride // _HEAD_DIM) + _PAGE, _HEAD_DIM), (_HEAD_DIM, 1))
    words = index_k_cache[0].view(torch.float32)
    inputs = (
        to(contiguous._view_last_dim_as_u32(q_fp8.contiguous().view(torch.uint8)), cutlass.Uint32),
        to(weights.contiguous(), cutlass.Float32, assumed_align=4),
        to(keys, cutlass.Uint8),
        to(words, cutlass.Float32, assumed_align=4),
        to(page_table[0], cutlass.Int32, assumed_align=4),
        to(row_ends, cutlass.Int32, assumed_align=4),
    )
    lists = to(counts, cutlass.Int32, assumed_align=4), to(candidates.reshape(-1), cutlass.Uint32, assumed_align=8)
    sizes = rows, stride // _PAGE_BYTES, stride // 4
    capacity = int(candidates.shape[1])
    if repair:
        facts = (("heads", heads), ("topk", TOPK), ("capacity", capacity))
        args = (*inputs, *lists, *sizes, to(missed, cutlass.Int32, assumed_align=4), current_cuda_stream())
        _launch("repair", build_repair_kernel(heads, TOPK, capacity), facts, args, **launch)
        return
    args = (*inputs, to(cuts, cutlass.Float32, assumed_align=4), *lists, *sizes, capacity, current_cuda_stream())
    _launch("stream", build_stream_kernel(heads, ctas), (("heads", heads), ("ctas", int(ctas))), args, **launch)


def run_candidate_topk_kernel(*, candidates, counts, out_values, out_indices, **launch):
    to = contiguous._to_kernel_tensor
    capacity, topk = int(candidates.shape[1]), int(out_indices.shape[1])
    args = (
        to(candidates.reshape(-1), cutlass.Uint32, assumed_align=8),
        to(counts, cutlass.Int32, assumed_align=4),
        to(out_values.reshape(-1), cutlass.Float32, assumed_align=4),
        to(out_indices.reshape(-1), cutlass.Int32, assumed_align=4),
        int(counts.shape[0]),
        current_cuda_stream(),
    )
    facts = (("topk", topk), ("capacity", capacity))
    _launch("candidate_topk", build_candidate_topk_kernel(topk, capacity), facts, args, **launch)


# Device index -> int32 (2,): rows whose list was too short and too long, summed over all searches. The caller may put a
# tensor here before the first launch; without one the counts go to scratch and are lost.
MISSED: dict[int, torch.Tensor] = {}


def supports_stream(*, rows: int, heads: int, topk: int, keys: int) -> bool:
    """Shapes of the ``packed_stream`` route. Its pages must also lie a multiple of 8,192 bytes apart."""
    return (
        supports_sweep(valid_q_rows=rows, num_heads=heads)
        and topk == TOPK
        and keys <= SAMPLE_CAPACITY * _STEPS[-1]
    )


def _scratch_parts(rows: int) -> tuple[int, ...]:
    """Sizes of: sample scores, whose room the candidate lists take over; cuts; counts; width; misses."""
    return max(-(-rows // _BLOCK_Q) * SAMPLE_CAPACITY * _BLOCK_Q, rows * 2 * CAPACITY), rows, rows, 1, 2


def stream_scratch_elements(rows: int) -> int:
    return sum(_scratch_parts(rows))


def run_stream_index(
    *, q_fp8, weights, index_k_cache, page_table, row_lengths, active_width, sample_keys, sample_scales, sample_ends,
    row_ends, scratch, out_values, out_indices, launchers=None, sink=None
):
    """Exact top-k key positions and scores of every row. ``scratch`` holds ``stream_scratch_elements(rows)`` float32 values.

    Without ``active_width`` the longest row is the width.
    """
    rows = int(q_fp8.shape[0])
    for name, tensor in dict(
        weights=weights, row_lengths=row_lengths, sample_ends=sample_ends, row_ends=row_ends, out_values=out_values,
        out_indices=out_indices,
    ).items():
        if int(tensor.shape[0]) != rows:
            raise ValueError(f"{name} has {int(tensor.shape[0])} rows, the queries have {rows}")
    if min(int(sample_keys.shape[0]), int(sample_scales.shape[0])) < SAMPLE_CAPACITY:
        raise ValueError("the search needs room for a full sample")
    if int(page_table.shape[0]) != 1 and int(page_table.stride(0)) != 0:
        raise ValueError("the search needs one page table for all rows")
    launch = {"launchers": launchers, "sink": sink}
    parts = _scratch_parts(rows)
    flat = scratch.reshape(-1)
    if int(flat.shape[0]) < sum(parts):
        raise ValueError(f"the search needs {sum(parts)} scratch elements, got {int(flat.shape[0])}")
    tile_scores, cuts, counts, width, missed = flat[: sum(parts)].split(parts)
    # The cut is the last reader of the sample scores and runs before the first candidate is written.
    candidates = tile_scores[: rows * 2 * CAPACITY].view(torch.uint32).view(rows, CAPACITY, 2)
    tile_scores = tile_scores[: -(-rows // _BLOCK_Q) * SAMPLE_CAPACITY * _BLOCK_Q]
    counts = counts.view(torch.int32)
    if active_width is None:
        active_width = width.view(torch.int32)
        torch.amax(row_lengths, dim=0, keepdim=True, out=active_width)
    run_sample_keys_kernel(
        index_k_cache=index_k_cache, page_table=page_table[0], row_lengths=row_lengths, active_width=active_width,
        sample_keys=sample_keys, sample_scales=sample_scales, sample_ends=sample_ends, row_ends=row_ends, **launch
    )
    sample_scales = sample_scales.view(torch.float32).view(-1)
    run_sample_scores_kernel(
        q_fp8=q_fp8, weights=weights, sample_keys=sample_keys, sample_scales=sample_scales, sample_ends=sample_ends,
        tile_scores=tile_scores, **launch
    )
    run_cut_kernel(
        tile_scores=tile_scores, row_ends=row_ends, sample_ends=sample_ends, active_width=active_width, cuts=cuts,
        counts=counts, **launch
    )
    lists = {
        "q_fp8": q_fp8, "weights": weights, "index_k_cache": index_k_cache, "page_table": page_table,
        "row_ends": row_ends, "counts": counts, "candidates": candidates,
    }
    run_stream_kernel(cuts=cuts, **lists, **launch)
    counter = MISSED.get(q_fp8.device.index) if type(q_fp8) is torch.Tensor else None
    missed = missed.view(torch.int32) if counter is None else counter
    run_stream_kernel(repair=True, missed=missed, **lists, **launch)
    run_candidate_topk_kernel(
        candidates=candidates, counts=counts, out_values=out_values, out_indices=out_indices, **launch
    )
