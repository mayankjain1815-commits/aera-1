#!/usr/bin/env python3
"""
AERA-1 link-level golden model.

L0/L2 of the chip stack: OFDM waveform, Rayleigh/TDL channel, a classical
LS+MMSE baseline, and a learned neural receiver.

Design: the network predicts a *correction to the LS channel estimate*
(zero-initialised head), and the exact MMSE demapper turns the corrected channel
into LLRs. Two reasons this beats predicting LLRs directly:
  (a) the learning signal is the channel itself, which we know in simulation, so
      the interpolation/denoising task is supervised instead of inferred through
      a quantiser;
  (b) in hardware the demapper stays exact and cheap; the network only replaces
      the interpolator.

The middle stack is a residual CNN *proxy* for the windowed-attention block in
../ARCHITECTURE.md. Same I/O contract, same linear-in-bandwidth property.

Usage:
  python3 nr_neural_rx.py train --steps 3000 --pilot-sc 12 --pilot-syms 2
  python3 nr_neural_rx.py eval  --snrs 0 5 10 15 20
  python3 nr_neural_rx.py export --out golden.npz
"""
import argparse, json, math, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- config
CFG = dict(
    n_fft=256, n_cp=32, n_sc=180, n_sym=14,
    pilot_sc=6, pilot_syms=(2, 11),
    n_taps=6, fd_hz=200.0, scs_khz=30.0,
)

# --------------------------------------------------------------------------- waveform
def qpsk_mod(bits):
    b = bits.astype(np.float32)
    return (((1 - 2 * b[..., 0]) + 1j * (1 - 2 * b[..., 1])) / math.sqrt(2)).astype(np.complex64)

def qpsk_demod_llr(x, var):
    a = math.sqrt(2.0)
    return np.stack([2 * a * x.real / var, 2 * a * x.imag / var], axis=-1)

def llr_to_bits(llr):
    return (llr < 0).astype(np.int8)

def gen_channel(rng, cfg):
    taps = cfg["n_taps"]
    pdp = np.exp(-np.arange(taps) / 1.5); pdp /= pdp.sum()
    a = (rng.normal(size=taps) + 1j * rng.normal(size=taps)) * np.sqrt(pdp / 2)
    ang = rng.uniform(0, 2 * np.pi, size=taps)
    t = np.arange(cfg["n_sym"]) / (cfg["scs_khz"] * 1e3)
    return (a[:, None] * np.exp(1j * 2 * np.pi * cfg["fd_hz"] * np.cos(ang)[:, None] * t[None, :])).astype(np.complex64)

def ofdm_modulate(grid, cfg):
    n_fft, n_cp = cfg["n_fft"], cfg["n_cp"]
    x = np.zeros((cfg["n_sym"], n_fft), np.complex64)
    off = (n_fft - cfg["n_sc"]) // 2
    x[:, off:off + cfg["n_sc"]] = grid
    td = np.fft.ifft(x, axis=1) * math.sqrt(n_fft)
    return np.concatenate([td[:, -n_cp:], td], axis=1).astype(np.complex64)

def ofdm_demodulate(td, cfg):
    n_fft, n_cp = cfg["n_fft"], cfg["n_cp"]
    grid = np.fft.fft(td[:, n_cp:n_cp + n_fft], axis=1) / math.sqrt(n_fft)
    off = (n_fft - cfg["n_sc"]) // 2
    return grid[:, off:off + cfg["n_sc"]].astype(np.complex64)

def apply_channel(td, h, cfg):
    taps = h.shape[0]
    out = np.zeros((cfg["n_sym"], td.shape[1] + taps - 1), np.complex64)
    for l in range(taps):
        out[:, l:l + td.shape[1]] += h[l][:, None] * td
    return out[:, :td.shape[1]].astype(np.complex64)

def make_pilot_mask(cfg):
    m = np.zeros((cfg["n_sym"], cfg["n_sc"]), bool)
    for s in cfg["pilot_syms"]:
        m[s, ::cfg["pilot_sc"]] = True
    return m

PILOT_VAL = np.complex64((1 + 1j) / math.sqrt(2))

def gen_frame(rng, snr_db, cfg):
    bits = rng.integers(0, 2, size=(cfg["n_sym"], cfg["n_sc"], 2), dtype=np.int8)
    x = qpsk_mod(bits)
    pm = make_pilot_mask(cfg)
    x[pm] = PILOT_VAL
    bits[pm] = 0
    h = gen_channel(rng, cfg)
    td = ofdm_modulate(x, cfg)
    y_td = apply_channel(td, h, cfg)
    sigma2 = 10 ** (-snr_db / 10)
    noise = (rng.normal(size=y_td.shape) + 1j * rng.normal(size=y_td.shape)) * math.sqrt(sigma2 / 2)
    return ofdm_demodulate(y_td + noise, cfg), bits, h, sigma2, x

def true_channel(h, cfg):
    """Exact frequency response per (symbol, subcarrier) from the tap set."""
    N = cfg["n_fft"]; off = (N - cfg["n_sc"]) // 2
    k = np.arange(off, off + cfg["n_sc"])
    return (h[:, :, None] * np.exp(-2j * np.pi *
            np.arange(h.shape[0])[:, None, None] * k[None, None, :] / N)).sum(0)

# --------------------------------------------------------------------------- estimation
def _interp_time(ps, Hp, n_sym):
    ps = np.asarray(ps, dtype=np.float64)
    out = np.empty((n_sym, Hp.shape[1]), Hp.dtype)
    for s in range(n_sym):
        if s <= ps[0]:
            out[s] = Hp[0]
        elif s >= ps[-1]:
            out[s] = Hp[-1]
        else:
            i1 = int(np.searchsorted(ps, s)); i0 = i1 - 1
            w = (s - ps[i0]) / (ps[i1] - ps[i0])
            out[s] = (1.0 - w) * Hp[i0] + w * Hp[i1]
    return out

def ls_channel_estimate(y, cfg):
    ps = list(cfg["pilot_syms"])
    pf = np.arange(0, cfg["n_sc"], cfg["pilot_sc"])
    Hp = np.stack([np.interp(np.arange(cfg["n_sc"]), pf, y[s, pf] / PILOT_VAL) for s in ps])
    return _interp_time(ps, Hp.astype(np.complex64), cfg["n_sym"])

def pilot_grid(y, cfg):
    Hp = np.zeros_like(y)
    pm = make_pilot_mask(cfg)
    Hp[pm] = y[pm] / PILOT_VAL
    return Hp

def mmse_llr(H, y, sigma2):
    """Exact MMSE demapper for QPSK given a channel estimate."""
    g = np.abs(H) ** 2
    x_unb = np.conj(H) * y / np.maximum(g, 1e-9)
    var = np.maximum(sigma2 / np.maximum(g, 1e-9), 1e-12)
    return qpsk_demod_llr(x_unb, var).astype(np.float32)

def baseline_llr(y, sigma2, cfg):
    return mmse_llr(ls_channel_estimate(y, cfg), y, sigma2)

# --------------------------------------------------------------------------- features
def _rms(a):
    p = float(np.mean(np.abs(a) ** 2))
    return math.sqrt(p) if p > 1e-12 else 1.0

def features(y, sigma2, cfg):
    """8 normalised planes plus the raw LS estimate and its scale."""
    H = ls_channel_estimate(y, cfg)
    Hp = pilot_grid(y, cfg)
    pm = make_pilot_mask(cfg).astype(np.float32)
    ny, nh, nph = _rms(y), _rms(H), _rms(Hp)
    snr = math.log10(1.0 + 1.0 / max(sigma2, 1e-9)) / 3.0
    planes = np.stack([
        y.real / ny, y.imag / ny,
        H.real / nh, H.imag / nh,
        Hp.real / nph, Hp.imag / nph,
        pm, np.full_like(pm, snr),
    ]).astype(np.float32)
    return dict(planes=planes, H=H, nh=nh, ny=ny)

# --------------------------------------------------------------------------- model
class ResBlock(nn.Module):
    def __init__(self, w, dil):
        super().__init__()
        self.c1 = nn.Conv2d(w, w, 3, padding=dil, dilation=dil)
        self.c2 = nn.Conv2d(w, w, 3, padding=dil, dilation=dil)
    def forward(self, x):
        return x + self.c2(F.gelu(self.c1(x)))

class NeuralRx(nn.Module):
    """Predicts a complex correction to the normalised LS channel estimate."""
    def __init__(self, cin=8, width=32, depth=3):
        super().__init__()
        self.embed = nn.Conv2d(cin, width, 3, padding=1)
        self.blocks = nn.Sequential(*[ResBlock(width, 1 << (i % 4)) for i in range(depth)])
        self.head = nn.Conv2d(width, 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    def forward(self, x):
        return self.head(self.blocks(F.gelu(self.embed(x))))

def macs_per_re(width=32, depth=3, cin=8):
    return cin * width * 9 + depth * 2 * width * width * 9 + width * 2

# --------------------------------------------------------------------------- torch demapper
def torch_llr(Hr, Hi, yr, yi, sigma2):
    """Differentiable MMSE demapper. Shapes (..., S, F)."""
    den = Hr * Hr + Hi * Hi + 1e-9
    xr = (Hr * yr + Hi * yi) / den
    xi = (Hr * yi - Hi * yr) / den
    var = sigma2 / den
    a = math.sqrt(2.0)
    return torch.stack([2 * a * xr / var, 2 * a * xi / var], dim=1)   # (B, 2, S, F)

def predict_H(model, planes, Hn_r, Hn_i, nh):
    """Corrected channel in real/imag, scaled back to physical units."""
    r = model(planes)                       # (B,2,S,F) residual on normalised H
    Hr = (Hn_r + r[:, 0]) * nh.view(-1, 1, 1)
    Hi = (Hn_i + r[:, 1]) * nh.view(-1, 1, 1)
    return Hr, Hi

# --------------------------------------------------------------------------- training
def sample_batch(rng, cfg, batch, snr_range=(0.0, 20.0), fd_choices=None):
    xs, hr, hi, yr, yi, htr, hti, s2s, ys, nhs = [], [], [], [], [], [], [], [], [], []
    for _ in range(batch):
        snr = rng.uniform(*snr_range)
        c = cfg
        if fd_choices:
            c = dict(cfg); c["fd_hz"] = float(rng.choice(fd_choices))
        y, bits, h, s2, _ = gen_frame(rng, snr, c)
        d = features(y, s2, c)
        Ht = true_channel(h, c)
        xs.append(d["planes"])
        hr.append(d["H"].real / d["nh"]); hi.append(d["H"].imag / d["nh"])
        yr.append(y.real); yi.append(y.imag)
        htr.append(Ht.real / d["nh"]); hti.append(Ht.imag / d["nh"])
        s2s.append(s2); ys.append(bits.transpose(2, 0, 1)); nhs.append(d["nh"])
    T = lambda a, dt=torch.float32: torch.tensor(np.stack(a), dtype=dt)
    return dict(x=T(xs), hr=T(hr), hi=T(hi), yr=T(yr), yi=T(yi),
                htr=T(htr), hti=T(hti), s2=T(s2s), bits=T(ys), nh=T(nhs))

@torch.no_grad()
def val_ber(model, cfg, frames=40, seed=99):
    rng = np.random.default_rng(seed)
    dm = ~make_pilot_mask(cfg)
    out = {}
    for snr in (5.0, 15.0):
        e = n = 0
        for _ in range(frames):
            y, bits, _, s2, _ = gen_frame(rng, snr, cfg)
            d = features(y, s2, cfg)
            hr, hi = predict_H(model,
                               torch.from_numpy(d["planes"][None]),
                               torch.from_numpy(d["H"].real[None] / d["nh"]),
                               torch.from_numpy(d["H"].imag[None] / d["nh"]),
                               torch.tensor([d["nh"]]))
            z = torch_llr(hr, hi, torch.from_numpy(y.real[None]),
                          torch.from_numpy(y.imag[None]), s2)[0].numpy()
            e += int((llr_to_bits(z.transpose(1, 2, 0)[dm]) != bits[dm]).sum()); n += bits[dm].size
        out[snr] = e / n
    return out

def train(args):
    cfg = dict(CFG); apply_overrides(cfg, args)
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    model = NeuralRx(cin=8, width=args.width, depth=args.depth)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    model.train()
    for step in range(1, args.steps + 1):
        b = sample_batch(rng, cfg, args.batch, fd_choices=args.fd_choices)
        hr, hi = predict_H(model, b["x"], b["hr"], b["hi"], b["nh"])
        # channel supervision (relative MSE) + bit supervision
        cmse = ((hr - b["htr"]) ** 2 + (hi - b["hti"]) ** 2).mean()
        z = torch_llr(hr, hi, b["yr"], b["yi"], b["s2"][:, None, None])
        bce = F.binary_cross_entropy_with_logits(-z, b["bits"])
        loss = bce + args.lam * cmse
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % max(1, args.steps // 12) == 0:
            model.eval(); vb = val_ber(model, cfg); model.train()
            print(f"step {step:5d}  loss {loss.item():.4f}  cmse {cmse.item():.4f}  "
                  f"BER@5dB {vb[5.0]:.4f}  @15dB {vb[15.0]:.5f}")
    torch.save({"state": model.state_dict(), "width": args.width,
                "depth": args.depth, "cfg": cfg}, args.out)
    n = sum(p.numel() for p in model.parameters())
    print(f"saved {args.out}  params={n}  MAC/RE={macs_per_re(args.width, args.depth)}  "
          f"FP8 weights={n/1024:.1f} KiB")

# --------------------------------------------------------------------------- evaluation
def evaluate(model, snrs, frames, cfg, seed=1234):
    rng = np.random.default_rng(seed)
    dm = ~make_pilot_mask(cfg)
    nbits = int(dm.sum()) * 2          # data bits per frame (constant)
    out = {}
    for snr in snrs:
        be_f, ne_f = [], []
        for _ in range(frames):
            y, bits, _, s2, _ = gen_frame(rng, snr, cfg)
            b = bits[dm]
            eb = int((llr_to_bits(baseline_llr(y, s2, cfg)[dm]) != b).sum())
            be_f.append(eb / nbits)
            if model is not None:
                d = features(y, s2, cfg)
                with torch.no_grad():
                    hr, hi = predict_H(model,
                                       torch.from_numpy(d["planes"][None]),
                                       torch.from_numpy(d["H"].real[None] / d["nh"]),
                                       torch.from_numpy(d["H"].imag[None] / d["nh"]),
                                       torch.tensor([d["nh"]]))
                    z = torch_llr(hr, hi, torch.from_numpy(y.real[None]),
                                  torch.from_numpy(y.imag[None]), s2)[0].numpy()
                ne_f.append(int((llr_to_bits(z.transpose(1, 2, 0)[dm]) != b).sum()) / nbits)

        def mean_se(v):
            v = np.asarray(v, np.float64)
            return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))

        mb, sb = mean_se(be_f)
        out[snr] = dict(baseline=mb, baseline_se=sb)
        if model is not None:
            mn, sn = mean_se(ne_f)
            out[snr].update(neural=mn, neural_se=sn)

    # Second pass: equivalent SNR gain, using the whole measured baseline curve.
    base_x = np.array(sorted(out))
    base_y = np.array([out[s]["baseline"] for s in base_x])

    def snr_at_ber(ber):
        """SNR at which the baseline reaches `ber`, interpolating and
        extrapolating linearly in log10(BER) beyond the measured ends."""
        z = -np.log10(base_y)
        zt = -np.log10(ber)
        ok = base_y > 0
        xs, zs = base_x[ok], z[ok]
        if zt <= zs[0]:
            s = (zs[1] - zs[0]) / (xs[1] - xs[0])
            return xs[0] + (zt - zs[0]) / s
        if zt >= zs[-1]:
            s = (zs[-1] - zs[-2]) / (xs[-1] - xs[-2])
            return xs[-1] + (zt - zs[-1]) / s
        return float(np.interp(zt, zs, xs))

    for snr in sorted(out):
        line = f"SNR {snr:5.1f} dB  baseline {out[snr]['baseline']:.4e}±{out[snr]['baseline_se']:.1e}"
        if model is not None:
            line += f"  neural {out[snr]['neural']:.4e}±{out[snr]['neural_se']:.1e}"
            if out[snr]["neural"] > 0 and len(base_x) >= 2:
                gain = snr_at_ber(out[snr]["neural"]) - snr
                out[snr]["gain_db"] = float(gain)
                line += f"  gain {gain:+.2f} dB"
        print(line)
    return out

def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = NeuralRx(cin=8, width=ck["width"], depth=ck["depth"])
    m.load_state_dict(ck["state"]); m.eval()
    return m, ck["cfg"]

# --------------------------------------------------------------------------- export
def export(args):
    cfg = dict(CFG); apply_overrides(cfg, args)
    model, ckcfg = load_model(args.ckpt)
    cfg.update({k: v for k, v in ckcfg.items() if k in cfg})
    rng = np.random.default_rng(7)
    y, bits, h, s2, x = gen_frame(rng, args.snr, cfg)
    d = features(y, s2, cfg)
    with torch.no_grad():
        hr, hi = predict_H(model, torch.from_numpy(d["planes"][None]),
                           torch.from_numpy(d["H"].real[None] / d["nh"]),
                           torch.from_numpy(d["H"].imag[None] / d["nh"]),
                           torch.tensor([d["nh"]]))
        z = torch_llr(hr, hi, torch.from_numpy(y.real[None]),
                      torch.from_numpy(y.imag[None]), s2)[0].numpy()
    np.savez_compressed(args.out, cfg=json.dumps(cfg), features=d["planes"], bits=bits,
                        llr_neural=z, llr_baseline=baseline_llr(y, s2, cfg),
                        H_hat=(hr[0].numpy() + 1j * hi[0].numpy()),
                        H_ls=d["H"], H_true=true_channel(h, cfg),
                        sigma2=s2, h=h, x=x, y=y)
    print(f"wrote {args.out}  features {d['planes'].shape}  llr {z.shape}  snr {args.snr} dB")

# --------------------------------------------------------------------------- cli
def apply_overrides(cfg, args):
    if getattr(args, "pilot_sc", None):     cfg["pilot_sc"] = args.pilot_sc
    if getattr(args, "pilot_syms", None):   cfg["pilot_syms"] = tuple(args.pilot_syms)
    if getattr(args, "fd", None) is not None: cfg["fd_hz"] = args.fd

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--pilot-sc", type=int)
        p.add_argument("--pilot-syms", type=int, nargs="+")
        p.add_argument("--fd", type=float)

    t = sub.add_parser("train"); common(t)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--lam", type=float, default=1.0, help="channel-MSE weight")
    t.add_argument("--fd-choices", type=float, nargs="+", default=None,
                   help="randomise Doppler per frame (domain randomisation)")
    t.add_argument("--width", type=int, default=32)
    t.add_argument("--depth", type=int, default=3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default=os.path.join(here, "neurorx.pt"))
    t.set_defaults(fn=train)

    e = sub.add_parser("eval"); common(e)
    e.add_argument("--ckpt", default=os.path.join(here, "neurorx.pt"))
    e.add_argument("--snrs", type=float, nargs="+", default=[0, 5, 10, 15, 20])
    e.add_argument("--frames", type=int, default=60)
    e.add_argument("--no-neural", action="store_true")
    def _eval(a):
        base = dict(CFG)
        model = None
        if not a.no_neural and os.path.exists(a.ckpt):
            try:
                model, ckcfg = load_model(a.ckpt)
                base.update({k: v for k, v in ckcfg.items() if k in base})
            except RuntimeError as e:
                print(f"[warn] checkpoint mismatch ({e}); baseline only.")
                model = None
        # command-line overrides win over the checkpoint's stored config
        cfg = dict(base); apply_overrides(cfg, a)
        evaluate(model, a.snrs, a.frames, cfg)
    e.set_defaults(fn=_eval)

    x = sub.add_parser("export"); common(x)
    x.add_argument("--ckpt", default=os.path.join(here, "neurorx.pt"))
    x.add_argument("--out", default=os.path.join(here, "golden.npz"))
    x.add_argument("--snr", type=float, default=10.0)
    x.set_defaults(fn=export)

    a = ap.parse_args(); a.fn(a)

if __name__ == "__main__":
    main()
