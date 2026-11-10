"""Fused MXFP8 A16 GEMM: each weight tile is decoded once per row tile.

The packed warp-MMA kernel converts every MXFP8 weight tile again for each
16-row M tile. This lowering loads an E4M3 tile and its UE8M0 scales, decodes
them in registers to the same BF16 values the expansion writes (E4M3 x 2^(e-127)
rounded once from FP32, exact in BF16), and feeds BF16 mma.sync with 16-128 row
tiles and FP32 accumulation. Split-K stores FP32 partials that one reduction
sums in slice order, so results are deterministic. Only the accumulation order
differs from the other A16 lowerings.

Decode takes two instructions per weight pair on SM120/SM121 (``_decode_tile``):
``cvt.rn.bf16x2.e4m3x2`` (exact: every E4M3 value is a BF16 normal) and an IEEE
``mul.rn.bf16x2`` by the BF16 power of two ``e << 7``. Both round the exact
product once, as the FP32 multiply and ``cvt.rn.bf16x2.f32`` they replace did, so
the decoded weights are bit-identical for all 256 x 256 code/exponent pairs
(e = 0 gives zero in both: ``ex2.approx.ftz`` flushes 2^-127). That is 2.5x fewer
instructions per weight, which counts when decode runs at the power cap.

Both kernels launch programmatically (PDL, SM90+): the launch may start while the previous kernel in
the stream still runs, and each CTA waits on griddepcontrol.wait before its first global access, then
releases the next programmatic launch. Only launch order changes, never the arithmetic.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._quantize import _scale_offset
from ._fused_tuning import fused_stages

FUSED_GROUP_M = 8
FUSED_REDUCE_BLOCK = 512


# Programmatic launches only for decode-sized calls (2026-11-10): at prefill row counts the next grid
# gains nothing from an early launch (the GEMM is compute-bound) and the WS PDL build lost 1.2% prefill.
FUSED_PDL_MAX_ROWS = 64


def fused_pdl(rows=None):
    """Programmatic launches need SM90+ (the fused path itself runs on SM120/SM121 only)."""
    if rows is not None and rows > FUSED_PDL_MAX_ROWS:
        return False
    return torch.cuda.get_device_capability()[0] >= 9


@triton.jit
def _pdl_enter(PDL: tl.constexpr):
    if PDL:
        # Wait for the previous grid (and, through its own wait, every earlier one) before touching
        # memory, then let the next programmatic launch start while this grid runs.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _decode_tile(w, e, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, G: tl.constexpr):
    """E4M3 [BLOCK_N, BLOCK_K] with UE8M0 [BLOCK_N, G] scales -> the exact BF16 weights."""
    # 2^(e-127) as BF16 is e << 7 (e = 0 encodes +0, matching the flushed FP32 exp2).
    scale = (e.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
    scale = tl.reshape(tl.broadcast_to(scale[:, :, None], (BLOCK_N, G, 32)), (BLOCK_N, BLOCK_K))
    return tl.inline_asm_elementwise(
        """
        {
        .reg .b16 lo, hi;
        mov.b32 {lo, hi}, $2;
        cvt.rn.bf16x2.e4m3x2 $0, lo;
        cvt.rn.bf16x2.e4m3x2 $1, hi;
        mul.rn.bf16x2 $0, $0, $3;
        mul.rn.bf16x2 $1, $1, $4;
        }
        """,
        "=r,=r,r,r,r",
        [w.to(tl.uint8, bitcast=True), scale],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=4,
    )

@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _a16_mxfp8_fused(
    A,
    W,
    S,
    C,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT: tl.constexpr,
    PDL: tl.constexpr = False,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n: tl.constexpr = N // BLOCK_N
    per_group = GROUP_M * num_n
    first_m = pid // per_group * GROUP_M
    size_m = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % per_group) % size_m
    pid_n = (pid % per_group) // size_m
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    G: tl.constexpr = BLOCK_K // 32
    rg = tl.arange(0, G)
    KS: tl.constexpr = K // SPLIT
    k_first = split * KS
    _pdl_enter(PDL)
    a_ptrs = A + rm.to(tl.int64)[:, None] * K + (k_first + rk)[None, :]
    w_ptrs = W + rn.to(tl.int64)[:, None] * K + (k_first + rk)[None, :]
    rows = rm[:, None] < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_first, k_first + KS, BLOCK_K):
        a = tl.load(a_ptrs, mask=rows, other=0.0)
        w = tl.load(w_ptrs)
        e = tl.load(S + _scale_offset(rn[:, None], (k0 // 32 + rg)[None, :], K // 32))
        weight = _decode_tile(w, e, BLOCK_N, BLOCK_K, G)
        acc = tl.dot(a, tl.trans(weight), acc)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    if SPLIT == 1:
        tl.store(C + rm.to(tl.int64)[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=rows)
    else:
        offsets = (split * M + rm.to(tl.int64))[:, None] * N + rn[None, :]
        tl.store(P + offsets, acc, mask=rows)


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _sum_split_partials(P, C, M, N: tl.constexpr, SPLIT: tl.constexpr, BLOCK: tl.constexpr,
                        PDL: tl.constexpr = False):
    _pdl_enter(PDL)
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    acc = tl.load(P + row * N + cols, mask, 0.0)
    for part in tl.static_range(1, SPLIT):
        acc += tl.load(P + (part * M + row) * N + cols, mask, 0.0)
    tl.store(C + row * N + cols, acc.to(tl.bfloat16), mask)


def fused_grid(config, m, n):
    return (triton.cdiv(m, config.tile_m) * (n // config.tile_n), config.split_k, 1)


def compile_fused(query, config):
    """Warm the fused GEMM (and its split reduction) for this plan's shape."""
    n, k = query.out_features, query.padded_in_features
    pdl = fused_pdl(query.num_tokens)
    programs = {
        "fused": _a16_mxfp8_fused.warmup(
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.uint8,
            torch.bfloat16,
            torch.float32,
            query.num_tokens,
            N=n,
            K=k,
            BLOCK_M=config.tile_m,
            BLOCK_N=config.tile_n,
            BLOCK_K=config.tile_k,
            GROUP_M=FUSED_GROUP_M,
            SPLIT=config.split_k,
            PDL=pdl,
            num_warps=config.mma_warps,
            num_stages=fused_stages(config),
            launch_pdl=pdl,
            grid=fused_grid(config, query.num_tokens, n),
        )
    }
    if config.split_k > 1:
        programs["fused_reduce"] = compile_fused_reduce(query, config)
    return programs


def compile_fused_reduce(query, config):
    """Warm only the ordered split-K reduction (the swap backend shares it without the fused GEMM)."""
    n = query.out_features
    pdl = fused_pdl(query.num_tokens)
    return _sum_split_partials.warmup(
        torch.float32,
        torch.bfloat16,
        query.num_tokens,
        N=n,
        SPLIT=config.split_k,
        BLOCK=FUSED_REDUCE_BLOCK,
        PDL=pdl,
        num_warps=4,
        num_stages=1,
        launch_pdl=pdl,
        grid=(query.num_tokens, triton.cdiv(n, FUSED_REDUCE_BLOCK), 1),
    )


def run_fused(programs, config, source, values, scale_bytes, out, workspace, m):
    n, k = out.shape[-1], source.shape[-1]
    pdl = programs["fused"].metadata.launch_pdl
    partials = (
        workspace[: config.split_k * m * n * 4].view(torch.float32)
        if config.split_k > 1
        else out
    )
    programs["fused"][fused_grid(config, m, n)](
        source,
        values,
        scale_bytes,
        out,
        partials,
        m,
        n,
        k,
        config.tile_m,
        config.tile_n,
        config.tile_k,
        FUSED_GROUP_M,
        config.split_k,
        pdl,
    )
    if config.split_k > 1:
        run_fused_reduce(programs, config, partials, out, m, n)
    return out


def run_fused_reduce(programs, config, partials, out, m, n):
    """The ordered split-K sum, with the PDL switch its warmup compiled."""
    reduce = programs["fused_reduce"]
    reduce[(m, triton.cdiv(n, FUSED_REDUCE_BLOCK), 1)](
        partials, out, m, n, config.split_k, FUSED_REDUCE_BLOCK, reduce.metadata.launch_pdl
    )
