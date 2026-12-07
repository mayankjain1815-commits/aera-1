#!/usr/bin/env python3
"""
E4M3 (float8) emulation used by the bit-true model and, later, the RTL.

E4M3 here is the ONNX/OCP E4M3FN layout used in arXiv:2609.31177:
  1 sign | 4 exponent (bias 7) | 3 mantissa
  finite range +-448, subnormals down to 2**-9, 0x7F/0xFF are NaN.

Quantisation is round-to-nearest over the representable set (exact, since the
set has 128 magnitudes). This is the definition the RTL comparator must match:
a 128-entry ROM of magnitudes and a 127-entry midpoint ROM.
"""
import numpy as np

# ---- build the representable magnitude table once -------------------------
def _decode_mag(b):
    e = (b >> 3) & 0xF
    m = b & 0x7
    if e == 0:
        return (m / 8.0) * (2.0 ** -6)          # subnormal
    return (1.0 + m / 8.0) * (2.0 ** (e - 7))

_MAGS = np.array([_decode_mag(b) for b in range(128)], dtype=np.float64)
# 0x7F is NaN; the largest finite magnitude is 0x7E = 448
FINITE = _MAGS[:-1]
MAX_FINITE = float(FINITE[-1])                   # 448.0
MIDPOINTS = (FINITE[:-1] + FINITE[1:]) / 2.0     # 126 boundaries

def quantize(x):
    """Round a float array to the nearest E4M3 value.

    Ties go to even (RNE), matching IEEE-754 and the RTL multiplier.  Without
    the tie rule a value exactly on a midpoint would round differently in
    software and silicon, and the exhaustive multiplier check would fail on
    those cases.  Saturates at +-448.
    """
    x = np.asarray(x, dtype=np.float64)
    s = np.sign(x)
    a = np.abs(x)
    idx = np.searchsorted(MIDPOINTS, a, side="left").astype(np.int64)  # 0..126
    # Exact midpoint -> pick the neighbour whose magnitude code is even.
    saf = np.clip(idx, 0, MIDPOINTS.shape[0] - 1)
    tie = (idx < MIDPOINTS.shape[0]) & (a == MIDPOINTS[saf])
    idx = np.where(tie & ((idx & 1) == 1), idx + 1, idx)
    idx = np.clip(idx, 0, FINITE.shape[0] - 1)
    q = np.where(a >= (FINITE[-1] + MAX_FINITE) / 2.0, MAX_FINITE, FINITE[idx])
    return (s * q).astype(np.float32)

def to_bits(x):
    """Quantise and return the 8-bit E4M3 encoding (uint8)."""
    q = quantize(x)
    sign = (q < 0).astype(np.uint8) << 7
    a = np.abs(q)
    idx = np.searchsorted(FINITE, a, side="left")
    idx = np.clip(idx, 0, FINITE.shape[0] - 1)
    return (sign | idx.astype(np.uint8))

def from_bits(b):
    b = np.asarray(b, dtype=np.uint8)
    sign = np.where((b & 0x80) != 0, -1.0, 1.0)
    mag = _MAGS[(b & 0x7F)]
    mag = np.where((b & 0x7F) == 0x7F, np.nan, mag)
    return (sign * mag).astype(np.float32)

def roundtrip_error(x):
    q = quantize(x)
    return float(np.max(np.abs(q - np.asarray(x, dtype=np.float64))))

def mul_bits(a, b):
    """E4M3 product with RNE rounding and NaN propagation.

    One rounding, at the output.  `from_bits` is exact (every E4M3 value is a
    dyadic rational), the float64 product of two E4M3 values is exact, and
    `to_bits` rounds it once.  This is the reference the RTL must match.
    """
    a = np.asarray(a, dtype=np.uint8)
    b = np.asarray(b, dtype=np.uint8)
    nan = ((a & 0x7F) == 0x7F) | ((b & 0x7F) == 0x7F)
    sign = ((a ^ b) & 0x80).astype(np.uint8)
    prod = from_bits(a).astype(np.float64) * from_bits(b).astype(np.float64)
    out = (to_bits(prod) & 0x7F) | sign       # preserve signed zero
    return np.where(nan, np.uint8(0x7F), out).astype(np.uint8)

def _selftest():
    # exact representable values survive
    for v in [0.0, 1.0, 2.0, 0.5, 448.0, -448.0, 2 ** -6, 2 ** -9]:
        assert np.isclose(quantize(v), v), (v, quantize(v))
    # saturation
    assert quantize(1e6) == 448.0 and quantize(-1e6) == -448.0
    # round-to-nearest picks the closer neighbour (spacing at 1.0 is 0.125)
    assert abs(quantize(1.07) - 1.125) < 1e-6
    assert abs(quantize(1.06) - 1.0) < 1e-6
    # bit round-trip is stable
    b = to_bits(np.array([0.0, 1.0, -1.0, 0.1, 448.0, -448.0, 1e-9]))
    assert np.allclose(from_bits(b), quantize(np.array([0.0, 1.0, -1.0, 0.1, 448.0, -448.0, 1e-9])))
    # independent check: |q - x| <= half the local spacing
    rng = np.random.default_rng(0)
    x = rng.normal(0, 3, 100000)
    q = quantize(x)
    assert np.all(np.abs(q - x) <= np.maximum(np.abs(x) * 2 ** -4, 2 ** -10))
    # multiplier: identity, saturation, NaN, signed zero
    assert mul_bits(to_bits([1.0])[0], to_bits([1.0])[0]) == to_bits([1.0])[0]
    assert mul_bits(to_bits([-2.0])[0], to_bits([3.0])[0]) == to_bits([-6.0])[0]
    assert from_bits(mul_bits(to_bits([448.0])[0], to_bits([2.0])[0])) == 448.0
    assert mul_bits(0x7F, to_bits([1.0])[0]) == 0x7F
    assert mul_bits(0x80, to_bits([1.0])[0]) == 0x80
    # exhaustive structural check: sign is xor, NaN in => NaN out
    bs = np.arange(256, dtype=np.uint8)
    aa, bb = np.meshgrid(bs, bs, indexing="ij")
    mm = mul_bits(aa.ravel(), bb.ravel())
    finite = (((aa.ravel() & 0x7F) != 0x7F) & ((bb.ravel() & 0x7F) != 0x7F))
    assert np.all(((mm & 0x80) == ((aa.ravel() ^ bb.ravel()) & 0x80))[finite])
    assert np.all((mm[~finite] & 0x7F) == 0x7F)
    print(f"E4M3 selftest OK  max finite {MAX_FINITE}  "
          f"mean |err| {np.mean(np.abs(q - x)):.5f}  p99 {np.percentile(np.abs(q-x),99):.5f}")

if __name__ == "__main__":
    _selftest()
