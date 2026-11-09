"""Swapped register-direct MXFP8 A16 GEMM for decode rows (``a16_backend="swap"``).

Same result bits as the fused Triton lowering (``_fused.py``) at the same split-K,
from a different machine schedule:

- the decoded weight is the MMA's left operand (``D[n, m] = W[n, :] . X[m, :]``), so
  one weight fragment, decoded once, feeds every token tile of the row block;
- each consumer thread reads its fragment's E4M3 bytes straight from the staged raw
  tile (``ld.shared.u32``) and decodes them in registers into the MMA operand: no
  decoded tile in shared memory, no CTA barrier per K step;
- one producer warp streams raw weight rows, activation rows and UE8M0 scale blocks
  with 16-byte ``cp.async`` copies into a ring of stages tracked by full/empty
  mbarriers (``cp.async.mbarrier.arrive.noinc``); the CTA is persistent and walks
  (row block, K slice) units, so the ring never drains between units.

Why the bits match (per output element of one K slice):
- weights decode with the fused kernel's exact instructions,
  ``cvt.rn.bf16x2.e4m3x2`` then ``mul.rn.bf16x2`` by the BF16 bit pattern ``e << 7``;
- the FP32 accumulator starts at +0 and takes one ``mma.sync.m16n8k16`` (BF16 x BF16,
  FP32 accumulate) per 16 K values, two per 32-K block in increasing K order, and
  each MMA gets the same K values in the same operand slots as in Triton's ``tl.dot``.
  The fused kernel's dot operands have ``kWidth = 4`` (the weights come from 8-bit
  codes), so in each 32-K block thread ``t`` holds K ``4t..4t+3`` and ``16+4t..19+4t``:
  the first MMA takes ``4t, 4t+1`` in slots ``2t, 2t+1`` and ``16+4t, 17+4t`` in
  slots ``2t+8, 2t+9``, the second MMA the other pair of each four. A plain K-contiguous
  k16 chain sums the same products in other groups and differs in ~0.1% of outputs;
- swapping A and B only transposes which output coordinate holds each chain;
- split 1 rounds with ``cvt.rn.bf16.f32``; split > 1 stores the FP32 partials in the
  fused layout and reuses its ordered ``_sum_split_partials`` reduction.

Weights stay in b12x's storage (row-major E4M3 [N, K], swizzled F8_128x4 UE8M0 scales):
prefill and the other lowerings read the same bytes. Thread (g, t) of consumer warp
``w`` owns weight rows ``L, L+32, L+64, L+96`` with ``L = 128 (w // 4) + 8 (w % 4) + g``,
the four rows whose scales share one 16-byte line of the 128x4 scale block, so one
``ld.shared.v4`` per 128 K brings all its scales. Its four E4M3 bytes ``4t..4t+3`` of a
row are one ``ld.shared.u32`` that decodes into the A registers of both MMAs of a block.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32

from ._swap_tuning import SWAP_ROWS, SWAP_TILE_K, SWAP_WARPS, swap_ctas, swap_stage_bytes, swap_stages


def _asm(result_types, operands, text, constraints, side_effects, loc, ip):
    struct = llvm.StructType.get_literal(result_types) if len(result_types) > 1 else (
        result_types[0] if result_types else None
    )
    return llvm.inline_asm(
        struct,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _unpack(result, count, loc, ip):
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(count)
    )


@dsl_user_op
def _a_fragments(base: Int32, offset: int, row_step: int, scale_lo: Uint32, scale_hi: Uint32,
                 *, loc=None, ip=None):
    """The A operands of both MMAs of one 32-K block, decoded from the raw E4M3 tile.

    ``base`` addresses (row L, byte 4t) of the stage; ``offset`` selects the row block
    and the 32-K block, ``row_step`` the fragment row g + 8. Word ``(row, 4t..4t+3)``
    splits into its low pair (first MMA) and high pair (second MMA); registers per MMA:
    0 = (row g, K 4t + pair), 1 = (row g+8, same), 2 = (row g, K 16 + 4t + pair),
    3 = (row g+8, same).
    """
    o0, o1 = offset, offset + row_step
    text = f"""{{
    .reg .b32 w0, w1, w2, w3;
    .reg .b16 l0, h0, l1, h1, l2, h2, l3, h3;
    ld.shared.u32 w0, [$8+{o0}];
    ld.shared.u32 w1, [$8+{o1}];
    ld.shared.u32 w2, [$8+{o0 + 16}];
    ld.shared.u32 w3, [$8+{o1 + 16}];
    mov.b32 {{l0, h0}}, w0;
    mov.b32 {{l1, h1}}, w1;
    mov.b32 {{l2, h2}}, w2;
    mov.b32 {{l3, h3}}, w3;
    cvt.rn.bf16x2.e4m3x2 $0, l0;
    cvt.rn.bf16x2.e4m3x2 $1, l1;
    cvt.rn.bf16x2.e4m3x2 $2, l2;
    cvt.rn.bf16x2.e4m3x2 $3, l3;
    cvt.rn.bf16x2.e4m3x2 $4, h0;
    cvt.rn.bf16x2.e4m3x2 $5, h1;
    cvt.rn.bf16x2.e4m3x2 $6, h2;
    cvt.rn.bf16x2.e4m3x2 $7, h3;
    mul.rn.bf16x2 $0, $0, $9;
    mul.rn.bf16x2 $1, $1, $10;
    mul.rn.bf16x2 $2, $2, $9;
    mul.rn.bf16x2 $3, $3, $10;
    mul.rn.bf16x2 $4, $4, $9;
    mul.rn.bf16x2 $5, $5, $10;
    mul.rn.bf16x2 $6, $6, $9;
    mul.rn.bf16x2 $7, $7, $10;
    }}"""
    result = _asm(
        [T.i32()] * 8,
        [
            Int32(base).ir_value(loc=loc, ip=ip),
            Uint32(scale_lo).ir_value(loc=loc, ip=ip),
            Uint32(scale_hi).ir_value(loc=loc, ip=ip),
        ],
        text,
        "=&r,=&r,=&r,=&r,=&r,=&r,=&r,=&r,r,r,r",
        True,
        loc,
        ip,
    )
    return _unpack(result, 8, loc, ip)


@dsl_user_op
def _lds_v2(base: Int32, offset: int, *, loc=None, ip=None):
    result = _asm(
        [T.i32()] * 2,
        [Int32(base).ir_value(loc=loc, ip=ip)],
        f"ld.shared.v2.b32 {{$0, $1}}, [$2+{offset}];",
        "=r,=r,r",
        True,
        loc,
        ip,
    )
    return _unpack(result, 2, loc, ip)


@dsl_user_op
def _cp_async_16(smem: Int32, gmem: Int64, *, loc=None, ip=None):
    _asm(
        [],
        [Int32(smem).ir_value(loc=loc, ip=ip), Int64(gmem).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _cp_async_arrive(mbar: Int32, *, loc=None, ip=None):
    """Arrive on ``mbar`` once this thread's earlier cp.async copies have landed (no pending increment)."""
    _asm(
        [],
        [Int32(mbar).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _scale_pair(word: Uint32, group: int, *, loc=None, ip=None) -> Uint32:
    """BF16x2 of 2^(e-127) for byte ``group`` of a scale word: both halves ``e << 7``."""
    selector = (group << 12) | (4 << 8) | (group << 4) | 4
    return Uint32(
        _asm(
            [T.i32()],
            [Uint32(word).ir_value(loc=loc, ip=ip)],
            f"{{ .reg .b32 x; prmt.b32 x, $1, 0, {selector}; shr.b32 $0, x, 1; }}",
            "=r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_global_bf16(address: Int64, value: Float32, *, loc=None, ip=None):
    _asm(
        [],
        [Int64(address).ir_value(loc=loc, ip=ip), Float32(value).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }",
        "l,f",
        True,
        loc,
        ip,
    )


def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


class SwapA16Gemm:
    """Persistent warp-specialized swapped MXFP8 A16 GEMM for one (N, K, split, row tile)."""

    def __init__(self, n, k, split, warps, tile_k, n_tiles, stages, ctas, pdl=False):
        if warps not in SWAP_WARPS or tile_k not in SWAP_TILE_K:
            raise ValueError("swap A16: warps 4/8, tile_k 64/128")
        self.n, self.k, self.split = int(n), int(k), int(split)
        self.warps, self.bk, self.nt = int(warps), int(tile_k), int(n_tiles)
        self.stages, self.ctas = int(stages), int(ctas)
        self.pdl = bool(pdl)
        self.bn = 32 * self.warps
        self.ks = self.k // self.split
        if self.n % self.bn or self.ks % max(128, self.bk) or not 1 <= self.nt <= SWAP_ROWS // 8:
            raise ValueError("swap A16: N % (32 warps), K slice % max(128, tile_k), 1..8 token tiles")
        self.nk = self.ks // self.bk
        self.nb = self.n // self.bn
        self.units = self.nb * self.split
        self.sc = max(1, 128 // self.bk)  # K steps per UE8M0 128x4 scale block (at least one)
        self.kb = max(1, self.bk // 128)  # scale blocks per K step and 128-row block
        self.wp = self.bk + 16  # raw weight row pitch: conflict-free u32 fragment reads
        self.xp = 2 * self.bk + 32  # activation row pitch: conflict-free v2 fragment reads
        self.w_bytes = self.bn * self.wp
        self.x_bytes = 8 * self.nt * self.xp
        self.s_bytes = (self.bn // 128) * self.kb * 512
        self.stage_bytes = swap_stage_bytes(8 * self.nt, self.warps, self.bk)
        self.threads = 32 * (self.warps + 1)

    def smem_bytes(self):
        return self.stages * self.stage_bytes + 16 * self.stages

    def _storage(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "ring": cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, self.stages * self.stage_bytes], 128
            ],
            "mbar": cute.struct.Align[cute.struct.MemRange[cutlass.Uint64, 2 * self.stages], 16],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        source: cute.Pointer,
        values: cute.Pointer,
        scales: cute.Pointer,
        out: cute.Pointer,
        partials: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(_flat(source), _flat(values), _flat(scales), _flat(out), _flat(partials), rows).launch(
            grid=(self.ctas, 1, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        values: cute.Tensor,
        scales: cute.Tensor,
        out: cute.Tensor,
        partials: cute.Tensor,
        rows: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        tid = Int32(tid)
        cta = Int32(cta)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        ring = shared_ptr_to_u32(storage.ring.data_ptr())
        mbar = storage.mbar.data_ptr()
        if tid == Int32(0):
            for i in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(mbar + i, Int32(32))
                cute.arch.mbarrier_init(mbar + (self.stages + i), Int32(self.warps))
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        my_units = (Int32(self.units) - cta + Int32(self.ctas - 1)) // Int32(self.ctas)
        if warp == Int32(0):
            self._produce(source, values, scales, rows, ring, mbar, cta, lane, my_units)
        else:
            self._consume(out, partials, rows, ring, mbar, cta, warp - Int32(1), lane, my_units)

    @cute.jit
    def _produce(self, source, values, scales, rows, ring, mbar, cta, lane, my_units):
        """One warp streams each stage with 16-byte cp.async copies, then arrives on its full barrier.

        Lane ``l`` copies chunk ``l % c`` of rows ``l // c + (32 / c) i`` (``c`` chunks per row) for the
        weights and the activations, and 16 bytes of each 512-byte scale block.
        """
        x_base = get_ptr_as_int64(source, Int64(0))
        w_base = get_ptr_as_int64(values, Int64(0))
        s_base = get_ptr_as_int64(scales, Int64(0))
        wc = self.bk // 16  # weight chunks per row
        xc = self.bk // 8  # activation chunks per row
        w_row = lane // Int32(wc)
        w_col = Int32(16) * (lane % Int32(wc))
        x_tok = lane // Int32(xc)
        x_col = Int32(16) * (lane % Int32(xc))
        w_src = w_base + Int64(w_row) * Int64(self.k) + Int64(w_col)
        w_dst = w_row * Int32(self.wp) + w_col
        x_src = x_base + Int64(x_tok) * Int64(2 * self.k) + Int64(x_col)
        x_dst = Int32(self.w_bytes) + x_tok * Int32(self.xp) + x_col
        s_src = s_base + Int64(16) * Int64(lane)
        s_dst = Int32(self.w_bytes + self.x_bytes) + Int32(16) * lane
        # PDL: the first stages' weights and scales stream before the preceding grid completes;
        # activations wait for it.
        pre = min(self.stages, self.nk) if self.pdl else 0
        if cutlass.const_expr(pre > 0):
            n_first = Int64(cta % Int32(self.nb)) * Int64(self.bn)
            k_first = Int64(cta // Int32(self.nb)) * Int64(self.ks)
            for ahead in cutlass.range_constexpr(pre):
                self._weights(ring + Int32(ahead * self.stage_bytes), w_src, w_dst, s_src, s_dst, n_first,
                              k_first + Int64(ahead * self.bk), ahead % self.sc == 0)
            cute.arch.griddepcontrol_wait()
        slot = Int32(0)
        phase = Int32(1)
        for i in cutlass.range(my_units, unroll=1):
            unit = cta + i * Int32(self.ctas)
            block = unit % Int32(self.nb)
            k_slice = unit // Int32(self.nb)
            n0 = Int64(block) * Int64(self.bn)
            for step in cutlass.range(self.nk, unroll=1):
                k0 = Int64(k_slice) * Int64(self.ks) + Int64(step) * Int64(self.bk)
                cute.arch.mbarrier_wait(mbar + (Int32(self.stages) + slot), phase)
                stage = ring + slot * Int32(self.stage_bytes)
                fresh = Int32(1)
                if cutlass.const_expr(pre > 0):
                    if i == Int32(0):
                        if step < Int32(pre):
                            fresh = Int32(0)
                if fresh == Int32(1):
                    self._weights(stage, w_src, w_dst, s_src, s_dst, n0, k0, step % Int32(self.sc) == Int32(0))
                x_at = x_src + k0 * Int64(2)
                for j in cutlass.range_constexpr(-(-8 * self.nt * xc // 32)):
                    if x_tok + Int32(j * (32 // xc)) < rows:
                        _cp_async_16(
                            stage + x_dst + Int32(j * (32 // xc) * self.xp),
                            x_at + Int64(j * (32 // xc) * 2 * self.k),
                        )
                _cp_async_arrive(shared_ptr_to_u32(mbar + slot))
                slot = slot + Int32(1)
                if slot == Int32(self.stages):
                    slot = Int32(0)
                    phase = phase ^ Int32(1)

    @cute.jit
    def _weights(self, stage, w_src, w_dst, s_src, s_dst, n0, k0, scales):
        """Issue one stage's weight rows (and its scale blocks when ``scales``)."""
        wc = self.bk // 16
        w_at = w_src + n0 * Int64(self.k) + k0
        for j in cutlass.range_constexpr(self.bn * wc // 32):
            _cp_async_16(
                stage + w_dst + Int32(j * (32 // wc) * self.wp),
                w_at + Int64(j * (32 // wc) * self.k),
            )
        if scales:
            s_at = s_src + (n0 // Int64(128) * Int64(self.k // 128) + k0 // Int64(128)) * Int64(512)
            for j in cutlass.range_constexpr(self.bn // 128):
                for b in cutlass.range_constexpr(self.kb):
                    _cp_async_16(
                        stage + s_dst + Int32(512 * (j * self.kb + b)),
                        s_at + Int64((j * (self.k // 128) + b) * 512),
                    )

    @cute.jit
    def _consume(self, out, partials, rows, ring, mbar, cta, cw, lane, my_units):
        nt = self.nt
        g = lane // Int32(4)
        t = lane % Int32(4)
        sub = cw % Int32(4)
        line = Int32(8) * sub + g
        row0 = Int32(128) * (cw // Int32(4)) + line
        w_off = row0 * Int32(self.wp) + Int32(4) * t
        s_off = Int32(self.w_bytes + self.x_bytes) + (cw // Int32(4)) * Int32(self.kb * 512) + line * Int32(16)
        x_off = Int32(self.w_bytes) + g * Int32(self.xp) + Int32(8) * t
        out_base = get_ptr_as_int64(out, Int64(0))
        part_base = get_ptr_as_int64(partials, Int64(0))
        acc = cute.make_rmem_tensor((2 * nt * 4,), Float32)
        sc = cute.make_rmem_tensor((16,), Uint32)
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()  # outputs and partials are written after the preceding grid
        slot = Int32(0)
        phase = Int32(0)
        for i in cutlass.range(my_units, unroll=1):
            unit = cta + i * Int32(self.ctas)
            block = unit % Int32(self.nb)
            k_slice = unit // Int32(self.nb)
            acc.fill(0.0)
            for outer in cutlass.range(self.nk // self.sc, unroll=1):
                for parity in cutlass.range_constexpr(self.sc):
                    cute.arch.mbarrier_wait(mbar + slot, phase)
                    stage = ring + slot * Int32(self.stage_bytes)
                    wbase = stage + w_off
                    xbase = stage + x_off
                    for p in cutlass.range_constexpr(self.bk // 32):
                        group = parity * (self.bk // 32) + p  # 32-K group within the stage's scale blocks
                        grp = group % 4
                        if cutlass.const_expr(grp == 0):  # a new 128-K scale block: this thread's 4 rows x 4 groups
                            words = ld_shared_v4_u32(stage + s_off + Int32(512 * (p // 4)))
                            for j in cutlass.range_constexpr(4):
                                for q in cutlass.range_constexpr(4):
                                    sc[4 * j + q] = _scale_pair(words[j], q)
                        # B fragments of both MMAs: (K 4t..4t+3, K 16+4t..19+4t) of token g
                        lo = []
                        hi = []
                        for j in cutlass.range_constexpr(nt):
                            lo.append(_lds_v2(xbase, 8 * j * self.xp + 64 * p))
                            hi.append(_lds_v2(xbase, 8 * j * self.xp + 64 * p + 32))
                        frags = []
                        for rt in cutlass.range_constexpr(2):
                            frags.append(
                                _a_fragments(
                                    wbase,
                                    64 * rt * self.wp + 32 * p,
                                    32 * self.wp,
                                    sc[4 * (2 * rt) + grp],
                                    sc[4 * (2 * rt + 1) + grp],
                                )
                            )
                        for half in cutlass.range_constexpr(2):
                            for rt in cutlass.range_constexpr(2):
                                a = frags[rt]
                                for j in cutlass.range_constexpr(nt):
                                    q = (rt * nt + j) * 4
                                    d = bf16_mma_m16n8k16_f32(
                                        acc[q], acc[q + 1], acc[q + 2], acc[q + 3],
                                        a[4 * half], a[4 * half + 1], a[4 * half + 2], a[4 * half + 3],
                                        lo[j][half], hi[j][half],
                                    )
                                    acc[q] = d[0]
                                    acc[q + 1] = d[1]
                                    acc[q + 2] = d[2]
                                    acc[q + 3] = d[3]
                    cute.arch.sync_warp()
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive(mbar + (Int32(self.stages) + slot))
                    slot = slot + Int32(1)
                    if slot == Int32(self.stages):
                        slot = Int32(0)
                        phase = phase ^ Int32(1)
            n_row = Int64(block) * Int64(self.bn) + Int64(row0)
            for rt in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(nt):
                    q = (rt * nt + j) * 4
                    tok = Int32(8 * j) + Int32(2) * t
                    for e in cutlass.range_constexpr(4):
                        token = tok + Int32(e % 2)
                        n_idx = n_row + Int64(64 * rt + 32 * (e // 2))
                        if token < rows:
                            if cutlass.const_expr(self.split == 1):
                                _st_global_bf16(
                                    out_base + (Int64(token) * Int64(self.n) + n_idx) * Int64(2), acc[q + e]
                                )
                            else:
                                offset = (Int64(k_slice) * Int64(rows) + Int64(token)) * Int64(self.n) + n_idx
                                st_global_f32(part_base + offset * Int64(4), acc[q + e])


def compile_swap(query, config, ordinal, sm_count):
    """Compile the swap GEMM (and the fused split reduction) for this plan's shape and row capacity."""
    import torch

    from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
    from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr

    from ._fused import compile_fused

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("swap A16 GEMM must be prewarmed before CUDA graph capture")
    n, k, rows = query.out_features, query.padded_in_features, query.num_tokens
    stages = swap_stages(rows, config.mma_warps, config.tile_k)
    launch = SwapA16Gemm(
        n,
        k,
        config.split_k,
        config.mma_warps,
        config.tile_k,
        -(-rows // 8),
        stages,
        swap_ctas(query, config, sm_count),
    )
    key = (n, k, launch.split, launch.warps, launch.bk, launch.nt, launch.stages, launch.ctas)
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    with torch.cuda.device(ordinal):
        programs = {
            "swap": b12x_compile(
                launch,
                *(make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=16) for t in _POINTER_TYPES),
                Int32(rows),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key("gemm.blockscaled.swap_a16", 1, key),
            )
        }
        if config.split_k > 1:
            # The fused lowering's ordered reduction: same partial layout, same sum order.
            programs["fused_reduce"] = compile_fused(query, config)["fused_reduce"]
    return programs


_POINTER_TYPES = (cutlass.BFloat16, cutlass.Uint8, cutlass.Uint8, cutlass.BFloat16, cutlass.Float32)


def run_swap(programs, config, source, values, scale_bytes, out, workspace, m):
    import torch
    import triton

    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr

    from ._fused import FUSED_REDUCE_BLOCK

    n = out.shape[-1]
    partials = (
        workspace[: config.split_k * m * n * 4].view(torch.float32)
        if config.split_k > 1
        else out
    )
    pointers = (
        make_ptr(t, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
        for t, x in zip(_POINTER_TYPES, (source, values, scale_bytes, out, partials))
    )
    programs["swap"](*pointers, Int32(m), current_cuda_stream())
    if config.split_k > 1:
        programs["fused_reduce"][(m, triton.cdiv(n, FUSED_REDUCE_BLOCK), 1)](
            partials, out, m, n, config.split_k, FUSED_REDUCE_BLOCK
        )
    return out
