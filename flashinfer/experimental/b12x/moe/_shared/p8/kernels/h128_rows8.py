"""H128 finishing pass for eight rows per warp, 32 neighbouring values per lane.

The one-row layout (four values per lane, 32 lanes per row) exchanges every value
in five of the seven butterfly levels: 80 shuffles per row for four transforms, each
one waiting for the one before. Here a row lives on four lanes. Five levels stay
inside a lane, and the other two are reached by swapping a finished column bit out
for a lane bit, which moves three quarters of the registers once: 15 shuffles per
row, 32 independent chains per lane.

Column bits. A lane holds registers ``k`` = 0..31. Lane bits 0 and 1 pick the part of
the row, lane bits 2..4 the row. Every column bit lives either in a register bit
("slot") or in one of the two lane bits. Slot 0 is plain. Slots 1 and 3 hold their
bit XOR lane bit 0, slots 2 and 4 XOR lane bit 1. That XOR is what makes a swap a
plain shuffle: the registers with slot bit 0 stay, the others go to the lane whose
bit differs, and no lane needs a select.

The levels run in the order 0..6 in every transform and each output is one rounded
sum, so the results have the same bits as the one-row pass.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op

from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_u32,
    ld_shared_v4_u32,
)

# Lane bit that a slot is XORed with. Slot 0 is plain.
SLOT_LANE_BIT = (None, 0, 1, 0, 1)

# Column bits 1, 3, 5 always follow lane bit 0, column bits 2, 4, 6 lane bit 1:
# the columns of lane part ``s`` are the columns of part 0 XOR ``s * 42``.
LANE_COLUMN_XOR = 42

# ("level", column bit) or ("swap", slot for lane bit 0, slot for lane bit 1).
H128_PROGRAMS = (
    (0, 1, 2, 3, 4, (3, 4), 5, 6),
    (0, 1, 2, (1, 2), 3, 4, 5, 6),
    (0, (3, 4), 1, 2, 3, 4, (1, 2), 5, 6),
    (0, 1, 2, (3, 4), 3, 4, 5, 6),
)

H128_SCALE = 0.088388347648


class Rows8Layout:
    """Which column bit each slot and each lane bit holds."""

    def __init__(self) -> None:
        self.slots = [0, 1, 2, 3, 4]
        self.lanes = [5, 6]

    def swap(self, slot0: int, slot1: int) -> None:
        if SLOT_LANE_BIT[slot0] != 0 or SLOT_LANE_BIT[slot1] != 1:
            raise ValueError(f"slots {slot0}, {slot1} do not follow lane bits 0, 1")
        self.slots[slot0], self.lanes[0] = self.lanes[0], self.slots[slot0]
        self.slots[slot1], self.lanes[1] = self.lanes[1], self.slots[slot1]

    def column(self, k: int) -> int:
        """Column of register ``k`` in lane part 0."""
        return sum(((k >> slot) & 1) << bit for slot, bit in enumerate(self.slots))


def scale_layouts() -> tuple[tuple[int, ...], ...]:
    """Columns (lane part 0) of the 16 register pairs before transforms 2, 3 and 4."""
    layout = Rows8Layout()
    out = []
    for program in H128_PROGRAMS[:3]:
        for step in program:
            if isinstance(step, tuple):
                layout.swap(*step)
        out.append(tuple(layout.column(2 * pair) for pair in range(16)))
    return tuple(out)


def swap_registers(ops, v, slot0: int, slot1: int):
    """Trade the column bits of two slots for the two lane bits.

    A value that comes from another lane was named with that lane's bits, so the other
    slots of the same lane bit change place too. The new names are fixed at trace time.
    """
    out = []
    for k in range(32):
        part = ((k >> slot0) & 1) | (((k >> slot1) & 1) << 1)
        source = k
        for slot, lane_bit in enumerate(SLOT_LANE_BIT):
            if lane_bit is not None and slot not in (slot0, slot1):
                source ^= ((part >> lane_bit) & 1) << slot
        out.append(ops.exchange(v[source], part) if part else v[source])
    return out


def h128_rows8(ops, v, layout: Rows8Layout, program, pair_scales=None):
    """One transform. ``pair_scales`` (16 packed FP16 pairs) multiplies its input."""
    v = list(v)
    for step in program:
        if isinstance(step, tuple):
            v = swap_registers(ops, v, *step)
            layout.swap(*step)
            continue
        slot = layout.slots.index(step)
        lane_bit = SLOT_LANE_BIT[slot]
        for k in range(32):
            if (k >> slot) & 1:
                continue
            hi = k | (1 << slot)
            if step == 0 and pair_scales is not None:
                v[k], v[hi] = ops.butterfly_scaled(v[k], v[hi], pair_scales[k >> 1])
            elif lane_bit is None:
                v[k], v[hi] = ops.butterfly(v[k], v[hi])
            else:
                v[k], v[hi] = ops.butterfly_xor(v[k], v[hi], lane_bit)
    return [ops.mul(x, H128_SCALE) for x in v]


def finish_rows8(ops, v, svh, pre, post, dsuh):
    """Weight rotation, activation, next rotation: 32 FP32 values per lane."""
    layout = Rows8Layout()
    v = h128_rows8(ops, v, layout, H128_PROGRAMS[0])
    v = h128_rows8(ops, v, layout, H128_PROGRAMS[1], svh)
    for pair in range(16):
        a, b = ops.mul_pair(v[2 * pair], v[2 * pair + 1], pre[pair])
        v[2 * pair], v[2 * pair + 1] = ops.activation(a), ops.activation(b)
    v = h128_rows8(ops, v, layout, H128_PROGRAMS[2], post)
    v = h128_rows8(ops, v, layout, H128_PROGRAMS[3], dsuh)
    if layout.slots != [0, 5, 6, 3, 4] or layout.lanes != [1, 2]:
        raise AssertionError(f"unexpected final layout {layout.slots} {layout.lanes}")
    return v


def quantize_rows8(ops, v):
    """E4M3 words and block scales of the final layout of ``finish_rows8``.

    Returns ``(stores, scale_word)``. ``stores[u]`` holds the four consecutive output
    words that start at word ``4 * (u ^ lane bit 1)`` of block ``lane & 3``.
    ``scale_word`` packs the four block scales in order, valid on lane part 0.
    """

    def reg(k0: int, block: int, k3: int, k4: int) -> int:
        return k0 | (block << 1) | (k3 << 3) | (k4 << 4)

    # Block = slots 1 and 2 (columns 5, 6). Each lane holds 8 of the 32 values.
    peak = []
    for block in range(4):
        m = None
        for k4 in range(2):
            for k3 in range(2):
                n = ops.max_abs(v[reg(0, block, k3, k4)], v[reg(1, block, k3, k4)])
                m = n if m is None else ops.max(m, n)
        peak.append(m)
    peak = [ops.max(peak[b], ops.exchange(peak[b ^ 1], 1)) for b in range(4)]
    peak = [ops.max(peak[b], ops.exchange(peak[b ^ 2], 2)) for b in range(4)]

    words = {}
    scale_bytes = []
    for block in range(4):
        scale_byte, inv_scale = ops.block_scale(peak[block])
        scale_bytes.append(scale_byte)
        for k4 in range(2):
            # Bytes 0, 1 are columns +0, +1 and bytes 2, 3 columns +8, +9 of the block.
            word = ops.pack_e4m3(
                [v[reg(k0, block, k3, k4)] for k3 in range(2) for k0 in range(2)],
                inv_scale,
            )
            word = ops.swap_halves_lane_bit0(word)
            # One lane per block: four lanes trade words of 4 bytes, not values.
            words[block, k4] = ops.exchange(word, block) if block else word

    stores = []
    for u in range(2):
        out = []
        for w1 in range(2):
            for w0 in range(2):
                k2 = u ^ w0
                out.append(
                    ops.select_lane_bit0(
                        words[(w1 ^ 1) | (k2 << 1), w0], words[w1 | (k2 << 1), w0]
                    )
                )
        stores.append(out)
    return stores, ops.pack_scale_bytes(scale_bytes)


@dsl_user_op
def _butterfly(a, b, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b)],
        "{ add.rn.f32 $0, $2, $3; sub.rn.f32 $1, $2, $3; }",
        "=&f,=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return _f32_results(result, 2, loc, ip)


@dsl_user_op
def _butterfly_xor(a, b, sign, *, loc=None, ip=None):
    """``sign * a + b`` and ``a - sign * b``: one rounding each, ``sign`` is +1 or -1."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, sign)],
        """
        {
            .reg .f32 nb;
            neg.f32 nb, $3;
            fma.rn.f32 $0, $2, $4, $3;
            fma.rn.f32 $1, nb, $4, $2;
        }
        """,
        "=&f,=f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return _f32_results(result, 2, loc, ip)


@dsl_user_op
def _butterfly_scaled(a, b, scales, *, loc=None, ip=None):
    """Butterfly of ``a * lo`` and ``b * hi``; the product of ``b`` is rounded first."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            Uint32(scales).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 h0, h1;
            .reg .f32 s0, s1, m, nm;
            mov.b32 {h0, h1}, $4;
            cvt.f32.f16 s0, h0;
            cvt.f32.f16 s1, h1;
            mul.rn.f32 m, $3, s1;
            neg.f32 nm, m;
            fma.rn.f32 $0, $2, s0, m;
            fma.rn.f32 $1, $2, s0, nm;
        }
        """,
        "=&f,=f,f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return _f32_results(result, 2, loc, ip)


@dsl_user_op
def _mul_pair(a, b, scales, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            Uint32(scales).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 h0, h1;
            .reg .f32 s0, s1;
            mov.b32 {h0, h1}, $4;
            cvt.f32.f16 s0, h0;
            cvt.f32.f16 s1, h1;
            mul.rn.f32 $0, $2, s0;
            mul.rn.f32 $1, $3, s1;
        }
        """,
        "=&f,=f,f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return _f32_results(result, 2, loc, ip)


@dsl_user_op
def _mul_const(x, value: float, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [
                cutlass.Float32(x).ir_value(loc=loc, ip=ip),
                cutlass.Float32(value).ir_value(loc=loc, ip=ip),
            ],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rotate_left(word, amount, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(word).ir_value(loc=loc, ip=ip),
                Uint32(amount).ir_value(loc=loc, ip=ip),
            ],
            "shf.l.wrap.b32 $0, $1, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _select_nonzero(test, if_set, if_zero, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(x).ir_value(loc=loc, ip=ip)
                for x in (test, if_set, if_zero)
            ],
            "{ .reg .pred p; setp.ne.u32 p, $1, 0; selp.b32 $0, $2, $3, p; }",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _f32_results(result, count: int, loc, ip):
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(count)
    )


class Rows8Ops:
    """Kernel side of the operations that ``finish_rows8`` and ``quantize_rows8`` use."""

    def __init__(self, lane: Int32, activation) -> None:
        bit0 = lane & Int32(1)
        bit1 = (lane >> Int32(1)) & Int32(1)
        self.lane_bit0 = Uint32(bit0)
        self.half_turn = Uint32(bit0 << Int32(4))
        self.signs = tuple(
            cutlass.Float32(1.0) - (bit << Int32(1)).to(cutlass.Float32)
            for bit in (bit0, bit1)
        )
        self.activation = activation

    def exchange(self, x, part: int):
        return cute.arch.shuffle_sync_bfly(x, offset=part)

    def butterfly(self, a, b):
        return _butterfly(a, b)

    def butterfly_xor(self, a, b, lane_bit: int):
        return _butterfly_xor(a, b, self.signs[lane_bit])

    def butterfly_scaled(self, a, b, scales):
        return _butterfly_scaled(a, b, scales)

    def mul(self, x, value: float):
        return _mul_const(x, value)

    def mul_pair(self, a, b, scales):
        return _mul_pair(a, b, scales)

    def max_abs(self, a, b):
        return fmax_f32(fabs_f32(a), fabs_f32(b))

    def max(self, a, b):
        return fmax_f32(a, b)

    def block_scale(self, peak):
        _, scale_byte = pow2_ceil_ue8m0(peak * cutlass.Float32(1.0 / 448.0))
        return scale_byte & Uint32(0xFF), ue8m0_to_output_scale(scale_byte)

    def pack_e4m3(self, values, inv_scale):
        return cvt_f32x4_to_e4m3x4(*(x * inv_scale for x in values))

    def swap_halves_lane_bit0(self, word):
        return _rotate_left(word, self.half_turn)

    def select_lane_bit0(self, if_set, if_zero):
        return _select_nonzero(self.lane_bit0, if_set, if_zero)

    def pack_scale_bytes(self, b):
        return (
            b[0] | (b[1] << Uint32(8)) | (b[2] << Uint32(16)) | (b[3] << Uint32(24))
        )


def load_pair_scales(scale_component, base: Int64, columns, column_xor: Int32):
    """The FP16 scale pairs of this lane's 16 register pairs, for one scale vector."""
    return [
        ld_global_nc_u32(
            get_ptr_as_int64(
                scale_component, base + Int64(Int32(column) ^ column_xor)
            )
        )
        for column in columns
    ]


def tile_byte_xor(part: int) -> int:
    """How the FP16 tile stores row part ``part``: columns 1..4 XOR the part's bits."""
    return (part * LANE_COLUMN_XOR & 30) << 1


def load_tile_rows8(tile_base: Int32, lane: Int32):
    """32 FP32 values per lane from the FP16 tile, eight rows of 256 B from ``tile_base``.

    The consumers store row ``r`` with ``tile_byte_xor`` and byte bits 4 and 5 XOR
    ``r & 3``: a lane reads 64 consecutive bytes in slot order, without bank conflicts.
    """
    row = lane >> Int32(2)
    part_base = tile_base + (row << Int32(8)) + ((lane & Int32(3)) << Int32(6))
    row_xor = (row & Int32(3)) << Int32(4)
    values = []
    for chunk in range(4):
        w = ld_shared_v4_u32(part_base + (Int32(chunk * 16) ^ row_xor))
        for pair in range(4):
            values.extend(_unpack_f16x2(w[pair]))
    return values


@dsl_user_op
def _unpack_f16x2(word, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 h0, h1;
            mov.b32 {h0, h1}, $2;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return _f32_results(result, 2, loc, ip)
