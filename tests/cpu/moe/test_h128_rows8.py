"""The eight-row H128 finishing pass against the one-row order, on the CPU.

Shuffles, slots and lane parts are simulated with numpy. A pass means that every output
word and every block scale has the same bits as the plain transform in column order.
"""

import numpy as np
import pytest

h = pytest.importorskip("b12x.moe._shared.p8.kernels.h128_rows8")

F32 = np.float32
LANE = np.arange(32)
BIT0 = LANE & 1
BIT1 = (LANE >> 1) & 1


def halves(words):
    lo = (words & 0xFFFF).astype(np.uint16).view(np.float16)
    hi = (words >> 16).astype(np.uint16).view(np.float16)
    return lo.astype(F32), hi.astype(F32)


def fma(a, b, c):
    return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(F32)


def to_byte(values):
    return (np.clip(np.rint(values), -127, 127).astype(np.int32) & 0xFF).astype(np.uint32)


def activation(x):
    y = np.maximum(F32(16) * np.tanh(x * F32(1 / 16)), F32(0))
    return y * y


def exponent(peak):
    return np.ceil(np.log2(np.maximum(peak, 1e-30) / 448))


class NumpyOps:
    def __init__(self):
        self.exchanges = 0

    def exchange(self, x, part):
        self.exchanges += 1
        return x[LANE ^ part]

    def butterfly(self, a, b):
        return a + b, a - b

    def butterfly_xor(self, a, b, lane_bit):
        sign = np.where((BIT0, BIT1)[lane_bit] == 1, F32(-1), F32(1))
        return sign * a + b, a - sign * b

    def butterfly_scaled(self, a, b, scales):
        lo, hi = halves(scales)
        m = b * hi
        return fma(a, lo, m), fma(a, lo, -m)

    def mul(self, x, value):
        return x * F32(value)

    def mul_pair(self, a, b, scales):
        lo, hi = halves(scales)
        return a * lo, b * hi

    def activation(self, x):
        return activation(x)

    def max_abs(self, a, b):
        return np.maximum(np.abs(a), np.abs(b))

    def max(self, a, b):
        return np.maximum(a, b)

    def block_scale(self, peak):
        e = exponent(peak)
        return (e + 127).astype(np.uint32) & 0xFF, np.exp2(-e).astype(F32)

    def pack_e4m3(self, values, inv_scale):
        b = [to_byte(v * inv_scale) for v in values]
        return b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24

    def swap_halves_lane_bit0(self, word):
        return np.where(BIT0 == 1, (word >> 16) | (word << 16), word).astype(np.uint32)

    def select_lane_bit0(self, if_set, if_zero):
        return np.where(BIT0 == 1, if_set, if_zero)

    def pack_scale_bytes(self, b):
        return b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24


def reference(rows, svh, pre, post, dsuh):
    columns = np.arange(128)

    def h128(x, scale=None):
        for level in range(7):
            lo = columns[(columns >> level) & 1 == 0]
            hi = lo | (1 << level)
            y = x.copy()
            if level == 0 and scale is not None:
                m = x[:, hi] * scale[hi]
                s = np.broadcast_to(scale[lo], m.shape)
                y[:, lo], y[:, hi] = fma(x[:, lo], s, m), fma(x[:, lo], s, -m)
            else:
                y[:, lo], y[:, hi] = x[:, lo] + x[:, hi], x[:, lo] - x[:, hi]
            x = y
        return x * F32(h.H128_SCALE)

    x = h128(h128(rows), svh)
    x = h128(h128(activation(x * pre), post), dsuh)
    payload = np.zeros((8, 32), np.uint32)
    scales = np.zeros(8, np.uint32)
    for r in range(8):
        for block in range(4):
            v = x[r, 32 * block : 32 * block + 32]
            e = exponent(np.abs(v).max())
            scales[r] |= np.uint32(int(e + 127) & 0xFF) << np.uint32(8 * block)
            q = to_byte(v * F32(np.exp2(-e)))
            for word in range(8):
                i = word << 2
                p = ((i >> 2) & 2) | ((i & 4) ^ ((i >> 2) & 4)) | (i & 16)
                for byte, offset in enumerate((0, 1, 8, 9)):
                    payload[r, 8 * block + word] |= q[p + offset] << np.uint32(8 * byte)
    return payload, scales


@pytest.mark.parametrize("seed", range(4))
def test_rows8_matches_one_row_order(seed):
    rng = np.random.default_rng(seed)
    rows = (rng.standard_normal((8, 128)) * 4).astype(np.float16)
    rows[2] = 0
    rows[3, ::3] = -0.0
    vectors = [
        (rng.standard_normal(128) + rng.choice([-1, 1], 128)).astype(np.float16)
        for _ in range(4)
    ]

    # The tile as the consumers store it.
    tile = np.zeros((8, 128), np.float16)
    for r in range(8):
        for column in range(128):
            part = column >> 5
            tile[r, ((column * 2) ^ h.tile_byte_xor(part) ^ ((r & 3) << 4)) // 2] = rows[r, column]
    values = []
    for chunk in range(4):
        start = (LANE & 3) * 32 + ((chunk * 16) ^ (((LANE >> 2) & 3) << 4)) // 2
        values += [tile[LANE >> 2, start + j].astype(F32) for j in range(8)]

    def pairs(vector, columns):
        bits = vector.view(np.uint16).astype(np.uint32)
        xor = (LANE & 3) * h.LANE_COLUMN_XOR
        return [bits[c ^ xor] | bits[(c ^ xor) + 1] << 16 for c in columns]

    columns = h.scale_layouts()
    ops = NumpyOps()
    svh, pre, post, dsuh = vectors
    out = h.finish_rows8(
        ops,
        values,
        pairs(svh, columns[0]),
        pairs(pre, columns[1]),
        pairs(post, columns[1]),
        pairs(dsuh, columns[2]),
    )
    stores, scale_word = h.quantize_rows8(ops, out)
    assert ops.exchanges == 134

    payload = np.zeros((8, 32), np.uint32)
    for lane in range(32):
        for half in range(2):
            first = (lane & 3) * 8 + 4 * (half ^ BIT1[lane])
            payload[lane >> 2, first : first + 4] = [w[lane] for w in stores[half]]
    want_payload, want_scales = reference(
        rows.astype(F32), *(v.astype(F32) for v in vectors)
    )
    np.testing.assert_array_equal(payload, want_payload)
    np.testing.assert_array_equal(scale_word[::4], want_scales)
