#!/usr/bin/env python3
"""
Gate G4: co-simulate the RTL MAC array against *real* model data.

tb_gemm.cpp proves the array is bit-exact on random INT8. This goes further and
proves it on the trained network: the first convolution's weights and the actual
golden feature planes from `golden.npz`, quantised to INT8, tiled exactly the way
the hardware would tile them.

It produces `chip/bittrue/cosim_vectors.bin`, which `tb_cosim.cpp` replays
through Verilator and checks bit-for-bit. It also reports how much accuracy the
INT8 datapath costs versus the float convolution — the number a hardware team
actually asks for.

    python3 cosim.py            # write vectors + numeric report
"""
import argparse, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
import nr_neural_rx as M

M_TILE, N_TILE, K_TILE = 8, 8, 32


def im2col(x, kh=3, kw=3):
    """x: (C,S,F) -> patches (C*kh*kw, S*F), zero padded."""
    C, S, F = x.shape
    xp = np.zeros((C, S + 2, F + 2), np.float32)
    xp[:, 1:-1, 1:-1] = x
    cols = np.empty((C * kh * kw, S * F), np.float32)
    r = 0
    for c in range(C):
        for i in range(kh):
            for j in range(kw):
                cols[r] = xp[c, i:i + S, j:j + F].reshape(-1)
                r += 1
    return cols


def q_sym(a, axis=None, clip_pct=100.0):
    """Symmetric INT8 quantisation; returns (int8, scale).

    clip_pct < 100 clips extreme outliers to the chosen percentile before
    choosing the scale. Real accelerators do exactly this: a handful of
    activation outliers otherwise consumes the whole INT8 range.
    """
    if clip_pct < 100.0:
        lim = np.percentile(np.abs(a), clip_pct)
        a = np.clip(a, -lim, lim)
    if axis is None:
        scale = float(np.abs(a).max()) / 127.0
        scale = scale if scale > 0 else 1.0
        return np.clip(np.round(a / scale), -127, 127).astype(np.int8), scale
    s = np.abs(a).max(axis=axis, keepdims=True) / 127.0
    s[s == 0] = 1.0
    return np.clip(np.round(a / s), -127, 127).astype(np.int8), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=os.path.join(HERE, "..", "model", "golden.npz"))
    ap.add_argument("--ckpt", default=os.path.join(HERE, "..", "model", "neurorx.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "cosim_vectors.bin"))
    ap.add_argument("--clip-pct", type=float, default=100.0,
                    help="activation percentile clipped before scale selection "
                         "(100 = no clipping; the tails here are real signal)")
    a = ap.parse_args()

    g = np.load(a.golden, allow_pickle=True)
    feats = g["features"].astype(np.float32)          # (8,14,180)
    print(f"golden features {feats.shape}  (snr {float(g['sigma2']):.3f} noise var)")

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    W = ck["state"]["embed.weight"].detach().numpy()  # (32,8,3,3)
    print(f"conv1 weights {W.shape}")

    # ---- quantise activations (global) and weights (per output channel) ----
    P, s_p = q_sym(im2col(feats), clip_pct=a.clip_pct)   # (72, 2520) int8
    Wf = W.reshape(W.shape[0], -1)                    # (32, 72)
    Wq, s_w = q_sym(Wf, axis=1)                       # (32, 72) int8, scale (32,1)

    C_int = Wq.astype(np.int32) @ P.astype(np.int32)  # exact INT32 conv1 output
    C_float = Wf.astype(np.float32) @ im2col(feats)   # float reference

    # numeric cost of the INT8 datapath on this layer
    C_deq = C_int.astype(np.float32) * (s_w * s_p)
    sig = float((C_float ** 2).mean())
    err = float(((C_deq - C_float) ** 2).mean())
    print(f"conv1 output RMS {np.sqrt(sig):.4f}  INT8 error RMS {np.sqrt(err):.4f}  "
          f"SNR {10*np.log10(sig/max(err,1e-30)):.1f} dB")

    # same layer at FP8 (E4M3), which is what the architecture actually uses
    import fp8
    Pi = fp8.quantize(im2col(feats)).astype(np.float32)
    Wf8 = fp8.quantize(Wf).astype(np.float32)
    C8 = Wf8 @ Pi
    e8 = float(((C8 - C_float) ** 2).mean())
    print(f"same layer at FP8 (E4M3): SNR {10*np.log10(sig/max(e8,1e-30)):.1f} dB "
          f"(global-scale INT8 was 20.6 dB)")

    # ---- tile exactly as the hardware would: 8 oc x 8 pixels, K split in 32s ----
    OC, PIX = C_int.shape
    k_chunks = [np.arange(i, min(i + K_TILE, Wf.shape[1])) for i in range(0, Wf.shape[1], K_TILE)]

    cases = []
    for oc0 in range(0, OC, M_TILE):
        for p0 in range(0, PIX, N_TILE):
            acc = np.zeros((M_TILE, N_TILE), np.int32)
            for kk in k_chunks:
                A = np.zeros((M_TILE, K_TILE), np.int8)
                B = np.zeros((K_TILE, N_TILE), np.int8)
                A[:, :len(kk)] = Wq[oc0:oc0 + M_TILE, kk]
                B[:len(kk), :] = P[kk][:, p0:p0 + N_TILE]
                exp = A.astype(np.int32) @ B.astype(np.int32)
                acc += exp
                cases.append((A, B, exp))
            assert np.array_equal(acc, C_int[oc0:oc0 + M_TILE, p0:p0 + N_TILE])

    with open(a.out, "wb") as f:
        np.uint32(len(cases)).tofile(f)
        for A, B, C in cases:
            A.tofile(f); B.tofile(f); C.astype(np.int32).tofile(f)

    print(f"wrote {len(cases)} GEMM cases ({len(k_chunks)} K-chunks x "
          f"{OC//M_TILE} oc-groups x {PIX//N_TILE} pixel-groups) -> {a.out}")
    print(f"  {len(cases)*M_TILE*N_TILE*K_TILE:,} MACs, {len(cases)*M_TILE*N_TILE} accumulators")
    print(f"  activation scale {s_p:.3e}, weight scale range "
          f"[{s_w.min():.3e}, {s_w.max():.3e}]")


if __name__ == "__main__":
    main()
