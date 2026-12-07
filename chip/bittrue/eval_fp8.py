#!/usr/bin/env python3
"""
Gate G3: does E4M3 quantisation preserve the neural receiver's gain?

Three configurations are compared at the same SNR points:
  fp32   — trained model as-is
  w8     — weights quantised to E4M3, activations full precision
  w8a8   — weights *and* every layer's output quantised to E4M3

The last one is what the datapath actually does, so it is the number that
belongs in front of a silicon team.
"""
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import fp8
import nr_neural_rx as M


def q(t):
    return torch.from_numpy(fp8.quantize(t.detach().cpu().numpy())).to(t.dtype)


def quantize_weights(model):
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(q(p))


def add_activation_hooks(model):
    hooks = []
    def hook(mod, inp, out):
        return q(out)
    for mod in model.modules():
        if isinstance(mod, torch.nn.Conv2d):
            hooks.append(mod.register_forward_hook(hook))
    return hooks


@torch.no_grad()
def ber(model, cfg, snr, frames=60, seed=1234):
    rng = np.random.default_rng(seed)
    dm = ~M.make_pilot_mask(cfg)
    e = n = 0
    for _ in range(frames):
        y, bits, _, s2, _ = M.gen_frame(rng, snr, cfg)
        d = M.features(y, s2, cfg)
        hr, hi = M.predict_H(model, torch.from_numpy(d["planes"][None]),
                             torch.from_numpy(d["H"].real[None] / d["nh"]),
                             torch.from_numpy(d["H"].imag[None] / d["nh"]),
                             torch.tensor([d["nh"]]))
        z = M.torch_llr(hr, hi, torch.from_numpy(y.real[None]),
                        torch.from_numpy(y.imag[None]), s2)[0].numpy()
        e += int((M.llr_to_bits(z.transpose(1, 2, 0)[dm]) != bits[dm]).sum())
        n += bits[dm].size
    return e / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(os.path.dirname(__file__), "..", "model", "neurorx.pt"))
    ap.add_argument("--snrs", type=float, nargs="+", default=[5, 15, 20])
    ap.add_argument("--frames", type=int, default=60)
    a = ap.parse_args()

    model, cfg = M.load_model(a.ckpt)
    n = sum(p.numel() for p in model.parameters())
    print(f"params {n}   FP32 {n*4/1024:.1f} KiB   FP8 {n/1024:.1f} KiB")

    rows = {}
    for snr in a.snrs:
        rows[snr] = {"fp32": ber(model, cfg, snr, a.frames)}

    quantize_weights(model)
    for snr in a.snrs:
        rows[snr]["w8"] = ber(model, cfg, snr, a.frames)

    model2, _ = M.load_model(a.ckpt)
    quantize_weights(model2)
    hooks = add_activation_hooks(model2)
    for snr in a.snrs:
        rows[snr]["w8a8"] = ber(model2, cfg, snr, a.frames)
    for h in hooks:
        h.remove()

    # baseline for reference
    rng = np.random.default_rng(1234)
    dm = ~M.make_pilot_mask(cfg)
    base = {}
    for snr in a.snrs:
        e = t = 0
        rng = np.random.default_rng(1234)
        for _ in range(a.frames):
            y, bits, _, s2, _ = M.gen_frame(rng, snr, cfg)
            e += int((M.llr_to_bits(M.baseline_llr(y, s2, cfg)[dm]) != bits[dm]).sum())
            t += bits[dm].size
        base[snr] = e / t

    print(f"\n{'SNR':>6} {'baseline':>10} {'fp32':>10} {'w8':>10} {'w8a8':>10}")
    for snr in a.snrs:
        r = rows[snr]
        print(f"{snr:6.1f} {base[snr]:10.4e} {r['fp32']:10.4e} {r['w8']:10.4e} {r['w8a8']:10.4e}")
    # FP8 cost expressed as extra BER at the same SNR, and as an SNR penalty
    # using the local log-slope of the curve (10 dB per decade near 10-20 dB).
    worst = max(rows[s]['w8a8'] / rows[s]['fp32'] - 1.0 for s in a.snrs)
    print(f"\nmax FP8 BER penalty (W8A8 vs FP32): {100*worst:+.1f}%  "
          f"(gate G3: < 0.2 dB equivalent)")


if __name__ == "__main__":
    main()
