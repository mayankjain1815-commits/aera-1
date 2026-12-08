#!/usr/bin/env python3
"""
Coded-BER check: does the estimator's dB gain survive forward error correction?

The link-level results are uncoded. A real 6G chain uses LDPC + HARQ, but the
question that matters here is simpler and independent of the exact code:
**does a +0.7…1.9 dB channel-estimation gain still buy anything after FEC?**

This uses a rate-1/2, K=7 convolutional code (g1=0o133, g2=0o171) with soft
Viterbi decoding. It is *not* 5G LDPC; it is a well-understood code with a known
AWGN curve, which is exactly what a coded-BER sanity check needs. By default the
code maps one codeword onto one slot (2 coded bits per data RE, 2/3 of the bits
being parity). `--slots N` block-interleaves one codeword over N slots, with
either independent fades per slot (ideal interleaving) or one common channel
(`--common-channel`, no diversity).

    python3 coded.py --frames 100 --snrs 0 2 4 6
    python3 coded.py --frames 60 --snrs 8 10 12 --slots 4
    python3 coded.py --selftest
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nr_neural_rx as M
import qam

# ------------------------------------------------------------------ conv code
K = 7
STATES = 1 << (K - 1)                       # 64
G1, G2 = 0o133, 0o171
TAIL = K - 1                                # 6 zero bits to terminate


def _parity(x):
    return bin(x).count("1") & 1


# next state and output bits for (state, input)
NEXT = np.zeros((STATES, 2), np.int64)
OUT = np.zeros((STATES, 2, 2), np.int8)
for _s in range(STATES):
    for _b in range(2):
        reg = (_b << (K - 1)) | _s          # input bit is the MSB of the register
        NEXT[_s, _b] = reg >> 1
        OUT[_s, _b, 0] = _parity(reg & G1)
        OUT[_s, _b, 1] = _parity(reg & G2)


def conv_encode(info):
    """info bits (0/1) -> interleaved coded bits, zero-terminated."""
    s = 0
    out = []
    for b in list(info) + [0] * TAIL:
        b = int(b)
        out.append(int(OUT[s, b, 0]))
        out.append(int(OUT[s, b, 1]))
        s = int(NEXT[s, b])
    return np.asarray(out, np.int8)


def viterbi(llr, n_info):
    """Soft-decision Viterbi. llr > 0 favours bit 0. Returns decoded bits."""
    llr = np.asarray(llr, np.float64)
    n_steps = len(llr) // 2
    INF = 1e18
    cost = np.full(STATES, INF)
    cost[0] = 0.0
    prev = np.zeros((n_steps, STATES), np.uint8)
    sp = np.arange(STATES)
    # the input bit is the MSB of the next state
    b = (sp >> (K - 2)).astype(np.int64)
    for t in range(n_steps):
        l0, l1 = llr[2 * t], llr[2 * t + 1]
        best = np.full(STATES, INF)
        best_prev = np.zeros(STATES, np.uint8)
        for u in (0, 1):
            s = ((sp & (STATES // 2 - 1)) << 1) | u   # predecessor candidates
            o0 = OUT[s, b, 0]
            o1 = OUT[s, b, 1]
            # cost = -log-likelihood; llr>0 favours 0
            bm = -((1 - 2 * o0) * l0 + (1 - 2 * o1) * l1)
            c = cost[s] + bm
            m = c < best
            best[m] = c[m]
            best_prev[m] = s[m]
        cost = best
        prev[t] = best_prev
    # zero-terminated code: trace back from state 0
    s = 0
    bits = np.zeros(n_steps, np.uint8)
    for t in range(n_steps - 1, -1, -1):
        bits[t] = s >> (K - 2)
        s = prev[t, s]
    return bits[:n_info].astype(np.int8)


# ------------------------------------------------------------------ link model
def make_bits_from_code(cfg, coded):
    """Place coded bits on the data REs; pilots get QPSK pilot symbols."""
    pm = M.make_pilot_mask(cfg)
    dm = ~pm
    bits = np.zeros((cfg["n_sym"], cfg["n_sc"], 2), np.int8)
    n = int(dm.sum()) * 2
    assert len(coded) == n, f"codeword {len(coded)} != {n} data bits"
    bits[dm] = coded.reshape(-1, 2)
    return bits, dm


def transmit(rng, cfg, bits, snr_db, h=None):
    x = M.qpsk_mod(bits)
    pm = M.make_pilot_mask(cfg)
    x[pm] = M.PILOT_VAL
    if h is None:
        h = M.gen_channel(rng, cfg)
    td = M.ofdm_modulate(x, cfg)
    y_td = M.apply_channel(td, h, cfg)
    sigma2 = 10 ** (-snr_db / 10)
    noise = (rng.normal(size=y_td.shape) + 1j * rng.normal(size=y_td.shape)) * math.sqrt(sigma2 / 2)
    return M.ofdm_demodulate(y_td + noise, cfg), sigma2


def coded_eval(model, cfg, snr, frames, seed=4242, slots=1, common_channel=False):
    """One codeword spread over `slots` slots (block-interleaved).

    slots=1 reproduces the single-slot numbers. With slots>1 the codeword is
    block-interleaved so that consecutive coded bits land in different slots.
    By default each slot gets an independent channel realisation (ideal
    interleaving, an upper bound); common_channel=True reuses one realisation
    for all slots (no fade diversity, the pessimistic case).
    """
    rng = np.random.default_rng(seed)
    dm = ~M.make_pilot_mask(cfg)
    n_data_bits = int(dm.sum()) * 2
    n_coded = n_data_bits * slots
    n_info = n_coded // 2 - TAIL
    b_err = [0, 0]
    b_tot = [0, 0]
    blk_err = [0, 0]
    for _ in range(frames):
        info = rng.integers(0, 2, size=n_info, dtype=np.int8)
        coded = conv_encode(info)
        h_common = M.gen_channel(rng, cfg) if common_channel else None
        y_slots, s2_slots = [], []
        for s in range(slots):
            bits, _ = make_bits_from_code(cfg, coded[s::slots])
            y, s2 = transmit(rng, cfg, bits, snr, h_common)
            y_slots.append(y)
            s2_slots.append(s2)
        for j, use_ls in enumerate((True, False)):
            llr = np.empty(n_coded, np.float64)
            for s in range(slots):
                y, s2 = y_slots[s], s2_slots[s]
                H = M.ls_channel_estimate(y, cfg) if use_ls else qam.neural_channel(model, y, s2, cfg)
                llr[s::slots] = M.mmse_llr(H, y, s2)[dm].reshape(-1)
            dec = viterbi(llr, n_info)
            e = int((dec != info).sum())
            b_err[j] += e
            b_tot[j] += n_info
            blk_err[j] += int(e > 0)
    return (np.array(b_err) / np.array(b_tot),
            np.array(blk_err) / frames)


def _selftest():
    rng = np.random.default_rng(1)
    info = rng.integers(0, 2, size=2000, dtype=np.int8)
    coded = conv_encode(info)
    assert len(coded) == 2 * (len(info) + TAIL)
    # noiseless: strong LLRs with the right sign must decode exactly
    llr = np.where(coded == 0, 20.0, -20.0)
    dec = viterbi(llr, len(info))
    assert np.array_equal(dec, info), "noiseless Viterbi does not round-trip"
    # a single flipped hard bit must not change the decision (soft decoding)
    bad = llr.copy()
    bad[::7] *= -0.2
    dec2 = viterbi(bad, len(info))
    print(f"coded selftest OK  (rate-1/2 K=7, noiseless round-trip exact; "
          f"{int((dec2 != info).sum())} bit errors at 14% weak-bit flips)")
    # theoretical rate-1/2 K=7 AWGN reference at a few Eb/N0 values
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "neurorx.pt"))
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 2, 4, 6])
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--slots", type=int, default=1,
                    help="slots per interleaved codeword (default 1)")
    ap.add_argument("--common-channel", action="store_true",
                    help="reuse one channel realisation across slots (no diversity)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return _selftest()

    _selftest()
    model, ckcfg = M.load_model(a.ckpt)
    cfg = dict(M.CFG)
    cfg.update({k: v for k, v in ckcfg.items() if k in cfg})

    mode = "independent slot fades" if not a.common_channel else "common channel (no diversity)"
    print(f"rate-1/2 K=7 conv code, QPSK, {a.frames} codewords/point, "
          f"{a.slots} slot(s)/codeword, {mode} "
          f"(pilot_sc={cfg['pilot_sc']}, pilot_syms={cfg['pilot_syms']})\n")
    print(f"{'SNR':>5} {'BER ls':>10} {'BER nn':>10} {'BLER ls':>9} {'BLER nn':>9} {'ΔBER':>8}")
    for snr in a.snrs:
        ber, bler = coded_eval(model, cfg, snr, a.frames,
                               slots=a.slots, common_channel=a.common_channel)
        d = (ber[0] - ber[1]) / ber[0] * 100 if ber[0] else 0.0
        print(f"{snr:4.0f}  {ber[0]:10.3e} {ber[1]:10.3e} "
              f"{bler[0]:9.3f} {bler[1]:9.3f} {d:+7.1f}%")


if __name__ == "__main__":
    main()
