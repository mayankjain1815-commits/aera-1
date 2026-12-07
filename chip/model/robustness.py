#!/usr/bin/env python3
"""
Channel-mismatch robustness: the model is trained at 200 Hz Doppler and
pilot_sc = 12. How does it behave when the deployment channel differs?

    python3 robustness.py
    python3 robustness.py --ckpt neurorx.pt --frames 40

Reports absolute BER for both receivers and the relative change, per condition.
A negative number is a case where the learned estimator is worse — reported
rather than hidden.
"""
import argparse, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nr_neural_rx as M

CASES = [
    ("nominal (fd 200, sc 12)", {}),
    ("2x Doppler (fd 400)",     {"fd_hz": 400.0}),
    ("slow fade (fd 50)",       {"fd_hz": 50.0}),
    ("denser pilots (sc 6)",    {"pilot_sc": 6}),
]


def run(model, cfg, snr, frames, seed=4242):
    dm = ~M.make_pilot_mask(cfg)
    nbits = int(dm.sum()) * 2
    rng = np.random.default_rng(seed)
    bf, nf = [], []
    for _ in range(frames):
        y, bits, _, s2, _ = M.gen_frame(rng, snr, cfg)
        b = bits[dm]
        bf.append(int((M.llr_to_bits(M.baseline_llr(y, s2, cfg)[dm]) != b).sum()) / nbits)
        d = M.features(y, s2, cfg)
        with torch.no_grad():
            hr, hi = M.predict_H(model, torch.from_numpy(d["planes"][None]),
                                 torch.from_numpy(d["H"].real[None] / d["nh"]),
                                 torch.from_numpy(d["H"].imag[None] / d["nh"]),
                                 torch.tensor([d["nh"]]))
            z = M.torch_llr(hr, hi, torch.from_numpy(y.real[None]),
                            torch.from_numpy(y.imag[None]), s2)[0].numpy()
        nf.append(int((M.llr_to_bits(z.transpose(1, 2, 0)[dm]) != b).sum()) / nbits)
    bf, nf = np.asarray(bf), np.asarray(nf)
    d = bf - nf                                    # paired over common frames
    return (bf.mean(), nf.mean(),
            d.mean(), d.std(ddof=1) / np.sqrt(len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "neurorx.pt"))
    ap.add_argument("--snrs", type=float, nargs="+", default=[15.0, 20.0])
    ap.add_argument("--frames", type=int, default=40)
    a = ap.parse_args()

    model, ckcfg = M.load_model(a.ckpt)
    base = dict(M.CFG); base.update({k: v for k, v in ckcfg.items() if k in base})

    print(f"checkpoint {os.path.basename(a.ckpt)}  ({a.frames} frames/point, ± is 1 s.e.)\n")
    print(f"{'condition':26s} {'SNR':>5} {'baseline':>10} {'neural':>10} {'ΔBER':>8} {'±':>6}")
    for name, over in CASES:
        cfg = dict(base); cfg.update(over)
        for snr in a.snrs:
            mb, mn, md, sd = run(model, cfg, snr, a.frames)
            print(f"{name:26s} {snr:4.0f}  {mb:8.3e} {mn:8.3e} {100*md/mb:+6.1f}% "
                  f"±{100*sd/mb:4.1f}")
        print()


if __name__ == "__main__":
    main()
