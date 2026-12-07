#!/usr/bin/env python3
"""
Exhaustive E4M3 multiplier vectors.

All 256 x 256 input pairs, including NaN, signed zero and every subnormal.
The RTL (`../rtl/fp8_mul.sv`) is checked against this file, so the multiplier
is verified by enumeration rather than by sampling.

Record layout: one byte a, one byte b, one byte expected y.
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fp8

OUT = os.path.join(HERE, "..", "rtl", "fp8_mul_vectors.bin")

a = np.repeat(np.arange(256, dtype=np.uint8), 256)
b = np.tile(np.arange(256, dtype=np.uint8), 256)
y = fp8.mul_bits(a, b)

rec = np.stack([a, b, y], axis=1).astype(np.uint8)
rec.tofile(OUT)
print(f"wrote {OUT}  {rec.shape[0]} vectors (all 256x256 pairs)")
