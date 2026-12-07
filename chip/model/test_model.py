#!/usr/bin/env python3
"""
Invariant tests for the AERA-1 golden model. Fast, no training required.

Checks the properties the whole result rests on, so a future edit cannot quietly
break them:

  1. noiseless round trip is bit-exact (waveform / pilot / LLR convention)
  2. a zero-initialised network is *exactly* the baseline (residual identity)
  3. the MMSE LLR matches its closed form
  4. perfect-CSI BER follows the Rayleigh 1/(2*gamma) law within noise
  5. E4M3 quantisation preserves representable values and saturates at 448

    python3 test_model.py
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "bittrue"))
import nr_neural_rx as M
import fp8


def test_noiseless_roundtrip():
    rng = np.random.default_rng(1)
    cfg = dict(M.CFG)
    dm = ~M.make_pilot_mask(cfg)
    # SNR is infinite: feed the exact noiseless waveform by using a huge SNR
    y, bits, _, _, _ = M.gen_frame(rng, 120.0, cfg)
    ber = (M.llr_to_bits(M.baseline_llr(y, 10 ** -12, cfg)[dm]) != bits[dm]).mean()
    assert ber == 0.0, f"noiseless BER should be 0, got {ber}"


def test_residual_identity():
    """Zero-init head => network output is exactly the LS estimate."""
    rng = np.random.default_rng(2)
    cfg = dict(M.CFG)
    model = M.NeuralRx(cin=8, width=8, depth=1)
    for p in model.parameters():
        p.data.zero_()
    y, _, _, s2, _ = M.gen_frame(rng, 10.0, cfg)
    d = M.features(y, s2, cfg)
    import torch
    with torch.no_grad():
        hr, hi = M.predict_H(model, torch.from_numpy(d["planes"][None]),
                             torch.from_numpy(d["H"].real[None] / d["nh"]),
                             torch.from_numpy(d["H"].imag[None] / d["nh"]),
                             torch.tensor([d["nh"]]))
    assert np.allclose(hr[0].numpy(), d["H"].real, atol=1e-5)
    assert np.allclose(hi[0].numpy(), d["H"].imag, atol=1e-5)
    # and therefore the LLRs equal the baseline exactly
    z = M.torch_llr(hr, hi, __import__("torch").from_numpy(y.real[None]),
                    __import__("torch").from_numpy(y.imag[None]), s2)[0].numpy()
    ref = M.baseline_llr(y, s2, cfg)
    assert np.allclose(z.transpose(1, 2, 0), ref, rtol=1e-4, atol=1e-4)


def test_mmse_closed_form():
    cfg = dict(M.CFG)
    rng = np.random.default_rng(3)
    y, _, _, s2, _ = M.gen_frame(rng, 10.0, cfg)
    H = M.ls_channel_estimate(y, cfg)
    mine = M.mmse_llr(H, y, s2)
    # L = 2*sqrt(2) * y*conj(H) / sigma^2   (equalisation cancels |H|^2)
    ref = np.stack([2 * np.sqrt(2) * (y * np.conj(H)).real / s2,
                    2 * np.sqrt(2) * (y * np.conj(H)).imag / s2], axis=-1)
    assert np.allclose(mine, ref, rtol=1e-4, atol=1e-4)


def test_rayleigh_slope():
    """Perfect-CSI QPSK over Rayleigh: BER ~ 1/(2*gamma); at 20 dB that is 5e-3."""
    cfg = dict(M.CFG)
    rng = np.random.default_rng(4)
    dm = ~M.make_pilot_mask(cfg)
    n = 60
    ber = 0.0
    for _ in range(n):
        y, bits, h, s2, _ = M.gen_frame(rng, 20.0, cfg)
        H = M.true_channel(h, cfg)
        ber += (M.llr_to_bits(M.mmse_llr(H, y, s2)[dm]) != bits[dm]).mean()
    ber /= n
    print(f"    perfect-CSI BER@20dB = {ber:.3e}  (theory 1/(2*gamma) = 5.0e-3)")
    assert 2.5e-3 < ber < 9e-3, f"perfect-CSI BER at 20 dB looks wrong: {ber}"


def test_qam_gray_and_ml():
    """16-QAM is unit power, Gray-labelled, and the generic ML rule agrees
    with the QPSK baseline's decisions exactly."""
    import qam
    assert abs(np.mean(np.abs(qam.SYMS16) ** 2) - 1.0) < 1e-12
    assert len(np.unique(qam.SYMS16)) == 16
    assert np.allclose(qam.modulate16(qam.LAB16), qam.SYMS16)
    qam._selftest()


def test_fp8_properties():
    x = np.array([0.0, 1.0, 2.0, 0.5, -1.0, 448.0, -448.0, 1e4, -1e4], np.float32)
    q = fp8.quantize(x)
    # representable values survive exactly
    for v in (0.0, 1.0, 2.0, 0.5, -1.0, 448.0, -448.0):
        assert np.isclose(fp8.quantize(np.float32(v)), v), v
    # saturation
    assert q[7] == 448.0 and q[8] == -448.0
    # bit round-trip stable
    assert np.allclose(fp8.from_bits(fp8.to_bits(q)), q)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(tests)} invariant tests passed")
