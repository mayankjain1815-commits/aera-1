#!/usr/bin/env python3
"""
Pilot-contamination / perturbation sweep — the security gate in ARCHITECTURE.md.

A neural receiver is not automatically robust to a corrupted pilot grid. This
script attacks the received pilots, gives the *same* corrupted observations to
both the LS+MMSE baseline and the learned estimator, and reports the BER cost.

Two attacks, both applied to the pilot REs of y:

  noise  additive complex Gaussian at the pilots, std = amount * rms(y_pilots)
  null   zero the first `amount` fraction of pilot subcarriers (partial-band
         jamming / pilot nulling)

    python3 perturb.py
    python3 perturb.py --snr 15 --frames 60
    python3 perturb.py --selftest

Reported gains are paired over common frames, like the other sweeps. A case
where the learned estimator degrades *more* than LS is reported, not hidden.
This is a random/structured attack, not a worst-case adversarial example.
"""
import argparse, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nr_neural_rx as M


def attack(y, kind, amount, rng, cfg):
    """Return a corrupted copy of the received grid y."""
    y = y.copy()
    if amount <= 0.0:
        return y
    pm = M.make_pilot_mask(cfg)
    p = y[pm]
    if kind == "noise":
        sd = amount * np.sqrt(np.mean(np.abs(p) ** 2))
        y[pm] = p + (rng.normal(size=p.shape) + 1j * rng.normal(size=p.shape)) * sd / np.sqrt(2)
    elif kind == "null":
        pf = np.arange(0, cfg["n_sc"], cfg["pilot_sc"])
        k = max(1, int(round(amount * len(pf))))
        y[:, pf[:k]] = 0
    else:
        raise ValueError(kind)
    return y


def ber_pair(model, cfg, snr, frames, kind, amount, seed=777):
    dm = ~M.make_pilot_mask(cfg)
    nbits = int(dm.sum()) * 2
    rng = np.random.default_rng(seed)
    bf, nf = [], []
    for i in range(frames):
        y, bits, _, s2, _ = M.gen_frame(rng, snr, cfg)
        arng = np.random.default_rng(10_000 + i)      # same attack for both receivers
        ya = attack(y, kind, amount, arng, cfg)
        b = bits[dm]
        bf.append(int((M.llr_to_bits(M.baseline_llr(ya, s2, cfg)[dm]) != b).sum()) / nbits)
        d = M.features(ya, s2, cfg)
        with torch.no_grad():
            hr, hi = M.predict_H(model, torch.from_numpy(d["planes"][None]),
                                 torch.from_numpy(d["H"].real[None] / d["nh"]),
                                 torch.from_numpy(d["H"].imag[None] / d["nh"]),
                                 torch.tensor([d["nh"]]))
            z = M.torch_llr(hr, hi, torch.from_numpy(ya.real[None]),
                            torch.from_numpy(ya.imag[None]), s2)[0].numpy()
        nf.append(int((M.llr_to_bits(z.transpose(1, 2, 0)[dm]) != b).sum()) / nbits)
    bf, nf = np.asarray(bf), np.asarray(nf)
    d = bf - nf
    return bf.mean(), nf.mean(), d.mean(), d.std(ddof=1) / np.sqrt(len(d))


CASES = [
    ("noise", 0.10), ("noise", 0.30), ("noise", 1.00),
    ("null",  0.10), ("null",  0.30),
]


def selftest(model, cfg):
    rng = np.random.default_rng(5)
    y, _, _, s2, _ = M.gen_frame(rng, 15.0, cfg)
    assert np.array_equal(attack(y, "noise", 0.0, rng, cfg), y)

    ya = attack(y, "noise", 0.30, rng, cfg)
    pm = M.make_pilot_mask(cfg)
    assert not np.array_equal(ya[pm], y[pm]) and np.array_equal(ya[~pm], y[~pm])

    yn = attack(y, "null", 0.10, rng, cfg)
    pf = np.arange(0, cfg["n_sc"], cfg["pilot_sc"])
    k = max(1, int(round(0.10 * len(pf))))
    assert np.all(yn[:, pf[:k]] == 0) and np.all(yn[:, pf[k:]] == y[:, pf[k:]])

    b0, n0, _, _ = ber_pair(model, cfg, 15.0, 3, "noise", 0.0, seed=11)
    assert 0.0 <= n0 <= 1.0 and 0.0 <= b0 <= 1.0
    print(f"perturb selftest OK  (identity at amount=0, attack localised to pilots; "
          f"clean BER {b0:.3e}/{n0:.3e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "neurorx.pt"))
    ap.add_argument("--snr", type=float, default=15.0)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    model, ckcfg = M.load_model(a.ckpt)
    cfg = dict(M.CFG); cfg.update({k: v for k, v in ckcfg.items() if k in cfg})
    if a.selftest:
        selftest(model, cfg)
        return

    print(f"checkpoint {os.path.basename(a.ckpt)}  SNR {a.snr:g} dB  "
          f"({a.frames} frames, ± is 1 s.e.)\n")
    print(f"{'attack':12s} {'amount':>6} {'baseline':>10} {'neural':>10} {'ΔBER':>8} {'±':>6}")
    b0, n0, _, _ = ber_pair(model, cfg, a.snr, a.frames, "noise", 0.0)
    print(f"{'clean':12s} {'—':>6} {b0:10.3e} {n0:10.3e} {100*(b0-n0)/b0:+7.1f}%")
    for kind, amount in CASES:
        mb, mn, md, sd = ber_pair(model, cfg, a.snr, a.frames, kind, amount)
        print(f"{kind:12s} {amount:6.2f} {mb:10.3e} {mn:10.3e} "
              f"{100*md/mb:+7.1f}% ±{100*sd/mb:4.1f}")


if __name__ == "__main__":
    main()
