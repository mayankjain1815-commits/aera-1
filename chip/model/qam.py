#!/usr/bin/env python3
"""
16-/64-/256-QAM generality check for the AERA-1 channel estimator.

The network estimates the *channel*, which is modulation-agnostic.  QPSK was
used for training because it makes the headroom easy to see.  This script asks
the honest question: does the same checkpoint still help when the data symbols
are 16-QAM or 64-QAM and the demapper has to produce 4 or 6 LLRs per RE?

Pilots stay QPSK (as in the standard), so the LS estimate and the network input
are unchanged.  Only the data symbols and the demapper change:

    L_k = ( min_{s: b_k=1} |y - H s|^2  -  min_{s: b_k=0} |y - H s|^2 ) / sigma^2

with Gray-labelled square QAM at unit average power.  This is the ML demapper
given the (estimated) channel — the same decision rule the QPSK path uses, so
the comparison isolates the estimator.

    python3 qam.py --mod 64 --frames 60
    python3 qam.py --mod 256 --frames 60 --snrs 20 25 30
    python3 qam.py --mod 256 --pilot-sc 6 --pilot-syms 2 11   # denser pilots
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nr_neural_rx as M


# --------------------------------------------------------------------------- QAM
def _gray(g):
    return g ^ (g >> 1)


def _inv_gray(g, nbits):
    """Inverse of the nbits Gray map: bits (MSB first) -> level index."""
    out = 0
    prev = 0
    for i in range(nbits):
        b = (g >> (nbits - 1 - i)) & 1
        prev = b ^ prev
        out = (out << 1) | prev
    return out


def _axis_levels(nbits):
    """Unit-average-power PAM levels for 2**nbits points, in Gray order."""
    g = np.arange(2 ** nbits)
    lv = (2 * g - (2 ** nbits - 1)).astype(np.float64)      # -7..7, -3..3, ...
    lv /= np.sqrt(np.mean(lv ** 2) * 2)                    # both axes -> unit Es
    return lv


def constellation(mod):
    """Return (symbols[M], labels[M, 2*nbits]) with Gray labelling, MSB first."""
    nbits = {16: 2, 64: 3, 256: 4}[mod]
    lv = _axis_levels(nbits)
    syms, labs = [], []
    for gi in range(2 ** nbits):
        for gq in range(2 ** nbits):
            syms.append(lv[gi] + 1j * lv[gq])
            bg_i, bg_q = _gray(gi), _gray(gq)
            labs.append([(bg_i >> (nbits - 1 - k)) & 1 for k in range(nbits)] +
                        [(bg_q >> (nbits - 1 - k)) & 1 for k in range(nbits)])
    return np.asarray(syms, np.complex128), np.asarray(labs, np.int64)


def modulate(bits, mod):
    """Gray-coded square QAM. bits shape (..., 2*nbits) -> complex symbols."""
    nbits = {16: 2, 64: 3, 256: 4}[mod]
    lv = _axis_levels(nbits)
    b = bits.astype(np.int64)
    # bits is (..., 2*nbits): keep the whole leading shape, not shape[:-2].
    gi = np.zeros(b.shape[:-1], np.int64)
    gq = np.zeros(b.shape[:-1], np.int64)
    for k in range(nbits):
        gi = (gi << 1) | b[..., k]
        gq = (gq << 1) | b[..., nbits + k]
    gi = np.vectorize(lambda g: _inv_gray(g, nbits))(gi)
    gq = np.vectorize(lambda g: _inv_gray(g, nbits))(gq)
    return (lv[gi] + 1j * lv[gq]).astype(np.complex64)


def ml_llr(H, y, sigma2, syms, labs):
    """Max-log ML LLRs. H, y: (S,F). Returns (S,F,2*nbits), <0 => bit 1."""
    d = np.abs(y[..., None] - H[..., None] * syms[None, None, :]) ** 2
    out = np.empty(d.shape[:2] + (labs.shape[1],), np.float32)
    for k in range(labs.shape[1]):
        one = labs[:, k] == 1
        d1 = d[..., one].min(axis=-1)
        d0 = d[..., ~one].min(axis=-1)
        out[..., k] = (d1 - d0) / max(sigma2, 1e-12)
    return out


# Backwards-compatible 16-QAM API (used by test_model.py and earlier docs).
SYMS16, LAB16 = constellation(16)


def modulate16(bits):
    return modulate(bits, 16)


def ml_llr16(H, y, sigma2):
    return ml_llr(H, y, sigma2, SYMS16, LAB16)


def gen_frame(rng, snr_db, cfg, mod):
    """Like nr_neural_rx.gen_frame but with M-QAM data and QPSK pilots."""
    nbits = {16: 2, 64: 3, 256: 4}[mod]
    bits = rng.integers(0, 2, size=(cfg["n_sym"], cfg["n_sc"], 2 * nbits), dtype=np.int8)
    x = modulate(bits, mod)
    pm = M.make_pilot_mask(cfg)
    x[pm] = M.PILOT_VAL
    bits[pm] = 0
    h = M.gen_channel(rng, cfg)
    td = M.ofdm_modulate(x, cfg)
    y_td = M.apply_channel(td, h, cfg)
    sigma2 = 10 ** (-snr_db / 10)
    noise = (rng.normal(size=y_td.shape) + 1j * rng.normal(size=y_td.shape)) * np.sqrt(sigma2 / 2)
    return M.ofdm_demodulate(y_td + noise, cfg), bits, h, sigma2


def neural_channel(model, y, sigma2, cfg):
    d = M.features(y, sigma2, cfg)
    with torch.no_grad():
        hr, hi = M.predict_H(model,
                             torch.from_numpy(d["planes"][None]),
                             torch.from_numpy(d["H"].real[None] / d["nh"]),
                             torch.from_numpy(d["H"].imag[None] / d["nh"]),
                             torch.tensor([d["nh"]]))
    return (hr[0].numpy() + 1j * hi[0].numpy()).astype(np.complex64)


def run(model, cfg, snr, frames, mod, seed=9001):
    syms, labs = constellation(mod)
    dm = ~M.make_pilot_mask(cfg)
    nbits = int(dm.sum()) * labs.shape[1]
    rng = np.random.default_rng(seed)
    bf, nf = [], []
    for _ in range(frames):
        y, bits, _, s2 = gen_frame(rng, snr, cfg, mod)
        b = bits[dm]
        lb = ml_llr(M.ls_channel_estimate(y, cfg), y, s2, syms, labs)
        bf.append(int((M.llr_to_bits(lb[dm]) != b).sum()) / nbits)
        Hn = neural_channel(model, y, s2, cfg)
        ln = ml_llr(Hn, y, s2, syms, labs)
        nf.append(int((M.llr_to_bits(ln[dm]) != b).sum()) / nbits)
    bf, nf = np.asarray(bf), np.asarray(nf)
    d = bf - nf
    return bf.mean(), nf.mean(), d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def _selftest():
    for mod in (16, 64, 256):
        s, l = constellation(mod)
        assert abs(np.mean(np.abs(s) ** 2) - 1.0) < 1e-12, f"{mod}-QAM not unit power"
        assert len(np.unique(s)) == mod
        assert np.allclose(modulate(l, mod), s), f"{mod}-QAM Gray map does not round-trip"
    # 3-D batch (n_sym, n_sc, 2*nbits) must match the flattened 2-D batch.
    # Regression: the old code used b.shape[:-2] and only worked for 2-D input.
    for mod in (16, 64, 256):
        nb = {16: 2, 64: 3, 256: 4}[mod]
        r = np.random.default_rng(mod)
        bb = r.integers(0, 2, size=(3, 5, 2 * nb), dtype=np.int8)
        xs = modulate(bb, mod)
        assert xs.shape == (3, 5), f"{mod}-QAM 3-D batch shape {xs.shape}"
        assert np.array_equal(xs.reshape(-1),
                              modulate(bb.reshape(-1, 2 * nb), mod)), \
            f"{mod}-QAM 3-D and 2-D batches disagree"
    # The generic ML rule must reproduce the QPSK baseline's decisions exactly.
    qs = np.array([1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j]) / np.sqrt(2)
    ql = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    cfg = dict(M.CFG)
    rng = np.random.default_rng(7)
    y, _, _, s2, _ = M.gen_frame(rng, 12.0, cfg)
    H = M.ls_channel_estimate(y, cfg)
    d = np.abs(y[..., None] - H[..., None] * qs[None, None, :]) ** 2
    llr = np.empty(d.shape[:2] + (2,))
    for k in range(2):
        one = ql[:, k] == 1
        llr[..., k] = d[..., one].min(-1) - d[..., ~one].min(-1)
    assert np.array_equal(M.llr_to_bits(llr),
                          M.llr_to_bits(M.baseline_llr(y, s2, cfg)))
    print("QAM selftest OK  (16/64/256 unit power, Gray round-trip, 3-D batching,"
          " QPSK ML == baseline)\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "neurorx.pt"))
    ap.add_argument("--mod", type=int, choices=(16, 64, 256), default=16)
    ap.add_argument("--pilot-sc", type=int, default=None,
                    help="override subcarrier pilot spacing (default: checkpoint)")
    ap.add_argument("--pilot-syms", type=int, nargs="+", default=None,
                    help="override pilot OFDM symbols (default: checkpoint)")
    ap.add_argument("--snrs", type=float, nargs="+", default=[5, 10, 15, 20])
    ap.add_argument("--frames", type=int, default=60)
    a = ap.parse_args()

    _selftest()
    model, ckcfg = M.load_model(a.ckpt)
    cfg = dict(M.CFG)
    cfg.update({k: v for k, v in ckcfg.items() if k in cfg})
    if a.pilot_sc is not None:
        cfg["pilot_sc"] = a.pilot_sc
    if a.pilot_syms is not None:
        cfg["pilot_syms"] = tuple(a.pilot_syms)

    print(f"{a.mod}-QAM data, QPSK pilots, checkpoint {os.path.basename(a.ckpt)}"
          f"  (pilot_sc={cfg['pilot_sc']}, pilot_syms={cfg['pilot_syms']})"
          f"  ({a.frames} frames/point, ± is 1 s.e. paired)\n")
    print(f"{'SNR':>5} {'baseline':>10} {'neural':>10} {'ΔBER':>8} {'±':>6}")
    res = {}
    for snr in a.snrs:
        mb, mn, md, sd = run(model, cfg, snr, a.frames, a.mod)
        res[snr] = (mb, mn)
        print(f"{snr:4.0f}  {mb:10.3e} {mn:10.3e} {100*md/mb:+7.1f}% {100*sd/mb:5.1f}")

    xs = np.array(sorted(res)); ys = np.array([res[s][0] for s in xs])
    if len(xs) < 2:
        print("\nequivalent gain: needs at least two SNR points")
        return
    z = -np.log10(ys)

    def snr_at(ber):
        zt = -np.log10(ber)
        if zt <= z[0]:
            s = (z[1] - z[0]) / (xs[1] - xs[0]); return xs[0] + (zt - z[0]) / s
        if zt >= z[-1]:
            s = (z[-1] - z[-2]) / (xs[-1] - xs[-2]); return xs[-1] + (zt - z[-1]) / s
        return float(np.interp(zt, z, xs))

    print("\nequivalent gain:")
    for snr in a.snrs:
        print(f"  {snr:4.0f} dB  {snr_at(res[snr][1]) - snr:+.2f} dB")


if __name__ == "__main__":
    main()
