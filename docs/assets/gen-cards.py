#!/usr/bin/env python3
"""
Generate the AERA-1 recruiting cards from measured data.

Why this exists: the previous card was generic dark-gradient AI art. These are
print-style (paper, ink, one accent) and every figure on them is a measured
number, plotted from the table below rather than drawn by hand.

Data source: chip/RESULTS.md, section "Link-level BER, QPSK" (150 independent
channel realisations, ±1 s.e.). Reproduce with the command in that section;
if those numbers change, change them here too.

    python3 docs/assets/gen-cards.py
    # then render with scripts/render-cards.sh
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent

# --- measured data: chip/RESULTS.md, QPSK BER table -------------------------
SNR = [0, 5, 10, 15, 20]
BASE = [3.0113e-01, 1.5905e-01, 8.2455e-02, 3.8182e-02, 1.9980e-02]
NEUR = [2.7434e-01, 1.3994e-01, 6.9576e-02, 3.0607e-02, 1.5691e-02]
GAIN_DB = [0.73, 0.97, 1.10, 1.71, 1.87]

# --- palette ---------------------------------------------------------------
PAPER = "#efece3"
INK = "#14110d"
VERM = "#d2380d"
GRAPH = "#6f695d"
HAIR = "#c9c2b2"


def ber_chart(w=544, h=322, l=52, r=14, t=16, b=44):
    """Log-scale BER vs SNR, measured LS+MMSE vs neural receiver."""
    import math

    lo, hi = 1.2e-2, 4.2e-1
    lx = lambda s: l + (s / 20.0) * (w - l - r)
    ly = lambda v: t + (1 - (math.log10(v) - math.log10(lo)) /
                        (math.log10(hi) - math.log10(lo))) * (h - t - b)

    p = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
         f'xmlns="http://www.w3.org/2000/svg" font-family="Menlo, monospace">']

    # horizontal grid + y labels
    for v, lbl in [(1.5e-2, "0.015"), (3e-2, "0.03"), (1e-1, "0.10"),
                   (3e-1, "0.30")]:
        y = ly(v)
        p.append(f'<line x1="{l}" y1="{y:.1f}" x2="{w-r}" y2="{y:.1f}" '
                 f'stroke="{HAIR}" stroke-width="0.7"/>')
        p.append(f'<text x="{l-9}" y="{y+3.4:.1f}" font-size="9.5" '
                 f'fill="{GRAPH}" text-anchor="end">{lbl}</text>')

    # x ticks
    for s in SNR:
        x = lx(s)
        p.append(f'<line x1="{x:.1f}" y1="{h-b}" x2="{x:.1f}" y2="{h-b+5}" '
                 f'stroke="{GRAPH}" stroke-width="0.8"/>')
        p.append(f'<text x="{x:.1f}" y="{h-b+18}" font-size="9.5" '
                 f'fill="{GRAPH}" text-anchor="middle">{s}</text>')
    p.append(f'<text x="{(l+w-r)/2:.0f}" y="{h-6}" font-size="9.5" '
             f'fill="{GRAPH}" text-anchor="middle" letter-spacing="1.4">'
             f'SNR · dB</text>')
    p.append(f'<text x="12" y="{t+8}" font-size="9.5" fill="{GRAPH}" '
             f'letter-spacing="1.2">BER</text>')

    # equivalent-gain arrow: neural @20 dB sits at the baseline's ~18.1 dB
    y20 = ly(NEUR[-1])
    x20 = lx(20)
    x18 = lx(20 - 1.87)
    p.append(f'<line x1="{x20:.1f}" y1="{y20:.1f}" x2="{x18:.1f}" y2="{y20:.1f}" '
             f'stroke="{VERM}" stroke-width="0.9" stroke-dasharray="3 3" '
             f'stroke-opacity="0.85"/>')
    p.append(f'<path d="M{x18+1:.1f} {y20:.1f} l6 -3.4 v6.8 z" fill="{VERM}"/>')
    p.append(f'<text x="{x18-6:.1f}" y="{y20-9:.1f}" font-size="10.5" '
             f'fill="{VERM}" text-anchor="end" font-weight="bold">+1.87 dB</text>')

    def series(vals, colour, dash, width, marker):
        pts = " ".join(f"{lx(s):.1f},{ly(v):.1f}" for s, v in zip(SNR, vals))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        out = [f'<polyline points="{pts}" fill="none" stroke="{colour}" '
               f'stroke-width="{width}" stroke-linejoin="round"{d}/>']
        if marker:
            for s, v in zip(SNR, vals):
                out.append(f'<circle cx="{lx(s):.1f}" cy="{ly(v):.1f}" r="3.1" '
                           f'fill="{PAPER}" stroke="{colour}" stroke-width="1.6"/>')
        return "".join(out)

    p.append(series(BASE, GRAPH, "5 4", 1.9, False))
    p.append(series(NEUR, VERM, None, 2.4, True))

    # legend
    ly0 = t + 4
    p.append(f'<line x1="{l+8}" y1="{ly0}" x2="{l+30}" y2="{ly0}" '
             f'stroke="{GRAPH}" stroke-width="1.9" stroke-dasharray="5 4"/>')
    p.append(f'<text x="{l+36}" y="{ly0+3.4}" font-size="9.8" fill="{GRAPH}">'
             f'LS+MMSE</text>')
    p.append(f'<line x1="{l+8}" y1="{ly0+15}" x2="{l+30}" y2="{ly0+15}" '
             f'stroke="{VERM}" stroke-width="2.4"/>')
    p.append(f'<text x="{l+36}" y="{ly0+18.4}" font-size="9.8" fill="{VERM}" '
             f'font-weight="bold">AERA-1 neural</text>')

    p.append("</svg>")
    return "".join(p)


def schedule(w=544, h=40):
    """The real attention-tile schedule: 8 score + 6 softmax + 8 output."""
    segs = [("SCORE", 8, INK), ("SOFTMAX", 6, VERM), ("OUTPUT", 8, GRAPH)]
    gap = 3
    n = 22
    cw = (w - gap * (n - 1)) / n
    p = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
         f'xmlns="http://www.w3.org/2000/svg" font-family="Menlo, monospace">']
    i = 0
    for name, count, colour in segs:
        x0 = i * (cw + gap)
        for k in range(count):
            p.append(f'<rect x="{x0 + k*(cw+gap):.1f}" y="0" width="{cw:.1f}" '
                     f'height="12" fill="{colour}" opacity="{0.92 if k == 0 else 0.72}"/>')
        span_w = count * cw + (count - 1) * gap
        p.append(f'<text x="{x0 + span_w/2:.1f}" y="{h-15}" font-size="8.2" '
                 f'fill="{GRAPH}" text-anchor="middle" letter-spacing="1.1">'
                 f'{name}</text>')
        p.append(f'<text x="{x0 + span_w/2:.1f}" y="{h-3}" font-size="8.6" '
                 f'fill="{INK}" text-anchor="middle">{count}</text>')
        i += count
    p.append("</svg>")
    return "".join(p)


# Poster's right column is narrower than the datasheet's: 458 px of usable
# width after the 600 px left column and the page padding.
CHART_W_POSTER = 456
CHART = ber_chart(w=CHART_W_POSTER, h=296)
CHART_B = ber_chart(w=544)
SCHED = schedule(w=CHART_W_POSTER, h=40)
SCHED_B = schedule(w=544)

STACK = ("SystemVerilog · Verilator · Yosys · ABC · sky130 HD · "
         "PyTorch · NumPy · Python · Make · GitHub Actions")
TAGS = ("#6G  #RTL  #SystemVerilog  #ASIC  #OpenSource  #PhysicalDesign  "
        "#DSP  #AI  #Wireless")

CARD_A = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>AERA-1 poster</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  html,body{background:__PAPER__}
  #card{position:relative;width:1200px;height:627px;overflow:hidden;
    background:__PAPER__;color:__INK__;
    font-family:"Helvetica Neue","Segoe UI",Arial,sans-serif;
    padding:44px 56px 0}
  #card::before{content:"";position:absolute;inset:0;pointer-events:none;
    background-image:radial-gradient(__HAIR__ 0.9px, transparent 0.9px);
    background-size:11px 11px;opacity:.5}
  .top{position:relative;display:flex;justify-content:space-between;
    align-items:baseline;border-bottom:2px solid __INK__;padding-bottom:9px}
  .brand{font-size:21px;font-weight:800;letter-spacing:4.5px}
  .meta{font-family:Menlo,monospace;font-size:10px;letter-spacing:1.6px;
    color:__GRAPH__;text-transform:uppercase}
  .grid{position:relative;display:grid;grid-template-columns:600px 1fr;
    gap:0;margin-top:26px}
  .left{padding-right:34px;border-right:1px solid __HAIR__}
  h1{font-size:104px;line-height:.86;letter-spacing:-4.5px;font-weight:800;
    color:__VERM__}
  .h1b{font-size:104px;line-height:.86;letter-spacing:-4.5px;font-weight:800;
    color:__VERM__}
  .kicker{margin-top:14px;font-size:22px;line-height:1.22;font-weight:600;
    color:__INK__;max-width:520px;letter-spacing:-.3px}
  .kicker span{color:__GRAPH__;font-weight:400}
  .claim{margin-top:10px;font-size:13.5px;line-height:1.4;max-width:520px;
    color:#3b352c}
  .claim b{color:__INK__}
  table{margin-top:22px;width:100%;border-collapse:collapse;
    font-family:Menlo,monospace;font-size:10.5px}
  td{padding:6px 0;border-bottom:1px solid __HAIR__;vertical-align:baseline}
  td.k{color:__GRAPH__;letter-spacing:.6px;width:46%}
  td.v{text-align:right;font-weight:bold;font-size:11.5px}
  .right{padding-left:30px}
  .cap{font-family:Menlo,monospace;font-size:9.6px;color:__GRAPH__;
    letter-spacing:.7px;line-height:1.45;margin-top:6px}
  .roles{margin-top:14px;font-family:Menlo,monospace;font-size:10px;
    letter-spacing:1.3px;color:__INK__}
  .roles b{color:__VERM__}
  .stack{margin-top:10px;font-family:Menlo,monospace;font-size:9px;
    line-height:1.6;color:#3b352c;max-width:560px}
  .stack b{color:__VERM__;letter-spacing:1.4px}
  .stages{margin-top:7px;font-family:Menlo,monospace;font-size:8.4px;
    line-height:1.6;color:#6f695d;max-width:560px;letter-spacing:.6px}
  .stages b{color:__INK__;font-weight:bold}
  .foot{position:absolute;left:56px;right:56px;bottom:18px;
    border-top:1px solid __HAIR__;padding-top:9px;
    display:flex;justify-content:space-between;align-items:flex-end;gap:20px}
  .tags{font-family:Menlo,monospace;font-size:9.8px;color:__VERM__;
    letter-spacing:.9px;line-height:1.6;max-width:600px}
  .cta{text-align:right;font-family:Menlo,monospace;font-size:10px;
    line-height:1.6;color:#3b352c;white-space:nowrap}
  .cta b{font-size:12.5px;color:__INK__;letter-spacing:.3px}
  .disc{position:absolute;left:56px;bottom:4px;font-family:Menlo,monospace;
    font-size:8.2px;color:#8d867a;letter-spacing:.4px}
</style></head><body>
<div id="card">
  <div class="top">
    <div class="brand">AERA-1</div>
    <div class="meta">Open AI-native 6G PHY · receive tile · model → bit-exact RTL → measured area</div>
  </div>

  <div class="grid">
    <div class="left">
      <h1>+1.87<span style="font-size:52px;letter-spacing:-1px"> dB</span></h1>
      <div class="kicker">BER over LS+MMSE at 20 dB<br>
        <span>measured · 150 channel realisations</span></div>
      <div class="claim">
        Learned channel estimator and windowed-attention receiver, taken all the
        way to <b>bit-exact RTL</b> and measured silicon area — not a slide.
      </div>
      <table>
        <tr><td class="k">RTL vs PyTorch co-sim</td><td class="v">1.28 M outputs · 0 mismatches</td></tr>
        <tr><td class="k">Attention tile</td><td class="v">22 cycles / window</td></tr>
        <tr><td class="k">sky130 HD area</td><td class="v">0.686 mm²</td></tr>
        <tr><td class="k">Earlier LUT-sharing idea</td><td class="v">rejected: 8.9 % area, 1.8× cycles</td></tr>
      </table>
      <div class="roles">
        OPEN ROLES &nbsp;<b>RTL / VERIFICATION (PRIORITY)</b> · PHYSICAL DESIGN · ML + PHY<br>
        5–8 h/week · remote · 12 weeks · volunteer, knowledge-sharing
      </div>
      <div class="stack"><b>STACK</b> &nbsp;__STACK__</div>
      <div class="stages"><b>STAGES</b> &nbsp;4-line email → 20-min call → 4-hour task → two-week mutual trial</div>
    </div>

    <div class="right">
      __CHART__
      <div class="cap">
        QPSK, link-level OFDM, ±1 s.e. bands smaller than the markers. Negative
        results kept: the LUT-sharing variant above lost on area × time and is
        reported as a loss.
      </div>
      __SCHED__
      <div class="cap">attention tile schedule, cycle-exact · 8 score + 6 softmax + 8 output</div>
    </div>
  </div>

  <div class="foot">
    <div class="tags">__TAGS__</div>
    <div class="cta">
      apply by email — 4 lines<br>
      <b>mayankjain1815@gmail.com</b><br>
      subject: AERA-1 — &lt;role&gt;<br>
      NVIDIA 6G Developer Program members only
    </div>
  </div>
  <div class="disc">Independent project using NVIDIA Aerial / NGC and open PDKs. Not an NVIDIA role, not an employment offer.</div>
</div>
</body></html>
"""

CARD_B = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>AERA-1 datasheet</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  html,body{background:__PAPER__}
  #card{position:relative;width:1200px;height:627px;overflow:hidden;
    background:__PAPER__;color:__INK__;
    font-family:"Helvetica Neue","Segoe UI",Arial,sans-serif;padding:0}
  .band{background:__INK__;color:__PAPER__;padding:14px 40px 12px;
    display:flex;justify-content:space-between;align-items:baseline}
  .band .n{font-size:26px;font-weight:800;letter-spacing:7px}
  .band .t{font-family:Menlo,monospace;font-size:9.2px;letter-spacing:1.5px;
    text-align:right;line-height:1.6;opacity:.82}
  .body{padding:18px 40px 0;display:grid;grid-template-columns:1fr 1fr;gap:30px}
  .col h2{font-family:Menlo,monospace;font-size:9px;letter-spacing:2.2px;
    color:__VERM__;text-transform:uppercase;border-bottom:1px solid __INK__;
    padding-bottom:5px;margin-bottom:8px}
  table{width:100%;border-collapse:collapse;font-family:Menlo,monospace;
    font-size:9.8px;margin-bottom:14px}
  td{padding:4.2px 0;border-bottom:1px solid __HAIR__;vertical-align:baseline}
  td.k{color:__GRAPH__;width:52%}
  td.v{text-align:right;font-weight:bold}
  .note{font-family:Menlo,monospace;font-size:8.6px;color:#8d867a;line-height:1.5}
  .big{font-size:56px;font-weight:800;letter-spacing:-2.5px;line-height:.9;
    color:__VERM__}
  .sub{font-size:12px;line-height:1.4;color:#3b352c;margin-top:8px}
  .sub b{color:__INK__}
  .strip{margin-top:10px}
  .stack{margin-top:10px;font-family:Menlo,monospace;font-size:9px;
    line-height:1.6;color:#3b352c;max-width:560px}
  .stack b{color:__VERM__;letter-spacing:1.4px}
  .stages{margin-top:7px;font-family:Menlo,monospace;font-size:8.4px;
    line-height:1.6;color:#6f695d;max-width:560px;letter-spacing:.6px}
  .stages b{color:__INK__;font-weight:bold}
  .foot{position:absolute;left:40px;right:40px;bottom:14px;
    border-top:2px solid __INK__;padding-top:8px;display:flex;
    justify-content:space-between;align-items:flex-end;gap:16px}
  .tags{font-family:Menlo,monospace;font-size:9.4px;color:__VERM__;
    letter-spacing:.8px;line-height:1.55;max-width:640px}
  .cta{text-align:right;font-family:Menlo,monospace;font-size:9.4px;
    line-height:1.55;color:#3b352c;white-space:nowrap}
  .cta b{color:__INK__;font-size:11.5px}
  .disc{position:absolute;left:40px;bottom:2px;font-family:Menlo,monospace;
    font-size:7.6px;color:#8d867a}
  .kv{display:flex;gap:22px;margin:2px 0 12px}
  .kv div{flex:1}
  .kv .l{font-family:Menlo,monospace;font-size:8px;letter-spacing:1.3px;
    color:__GRAPH__;margin-bottom:2px}
  .kv .x{font-size:15px;font-weight:700;letter-spacing:-.2px}
</style></head><body>
<div id="card">
  <div class="band">
    <div class="n">AERA-1</div>
    <div class="t">AI-NATIVE 6G PHY RECEIVE TILE<br>MODEL → BIT-EXACT RTL → MEASURED AREA</div>
  </div>

  <div class="body">
    <div class="col">
      <h2>Measured result</h2>
      <div class="big">+1.87 dB</div>
      <div class="sub">BER gain over LS+MMSE at 20 dB, 150 independent channel
      realisations, QPSK link-level OFDM. <b>+0.73 dB at 0 dB</b>; gate met from
      10 dB upward.</div>
      <div class="strip">__CHART__</div>
      <div class="note">±1 s.e. bands are smaller than the markers.</div>
    </div>

    <div class="col">
      <h2>Evidence</h2>
      <table>
        <tr><td class="k">RTL ↔ PyTorch co-simulation</td><td class="v">1,281,024 outputs</td></tr>
        <tr><td class="k">mismatches</td><td class="v">0</td></tr>
        <tr><td class="k">attention tile, lane-parallel</td><td class="v">22 cycles / window</td></tr>
        <tr><td class="k">sky130 HD area (fast map)</td><td class="v">0.686 mm²</td></tr>
        <tr><td class="k">generic cells / flops</td><td class="v">106,660 / 4,704</td></tr>
        <tr><td class="k">LUT time-sharing variant</td><td class="v">rejected (see below)</td></tr>
      </table>
      <h2>Negative result, kept</h2>
      <div class="note">Time-sharing the exp/reciprocal LUTs saved <b>8.9 %</b>
      area for <b>1.8×</b> the cycles — 40 vs 22 — and needs 4 tiles instead of 2
      at the target throughput. Area × time is <b>69 % worse</b>. Reported as a
      loss, and the earlier “LUTs dominate area” claim is retired.</div>
      <h2 style="margin-top:12px">Schedule</h2>
      <div class="strip">__SCHED__</div>
      <div class="kv" style="margin-top:8px">
        <div><div class="l">ROLES</div><div class="x">RTL / VERIF first</div></div>
        <div><div class="l">COMMITMENT</div><div class="x">5–8 h/wk · 12 wks</div></div>
        <div><div class="l">TERMS</div><div class="x">volunteer</div></div>
      </div>
    </div>
  </div>

  <div class="foot">
    <div class="tags">__TAGS__<br>
      <span style="color:#3b352c">STACK &nbsp;__STACK__</span></div>
    <div class="cta">apply by email — 4 lines<br><b>mayankjain1815@gmail.com</b><br>
      subject: AERA-1 — &lt;role&gt; · NVIDIA 6G Developer Program members only</div>
  </div>
  <div class="disc">Independent project using NVIDIA Aerial / NGC and open PDKs. Not an NVIDIA role, not an employment offer.</div>
</div>
</body></html>
"""


def fill(tpl):
    return (tpl.replace("__PAPER__", PAPER).replace("__INK__", INK)
               .replace("__VERM__", VERM).replace("__GRAPH__", GRAPH)
               .replace("__HAIR__", HAIR).replace("__CHART__", CHART)
               .replace("__SCHED__", SCHED).replace("__STACK__", STACK)
               .replace("__TAGS__", TAGS))


def main():
    (OUT / "aera-1-card-poster.html").write_text(fill(CARD_A))
    sheet = (fill(CARD_B).replace(CHART, CHART_B).replace(SCHED, SCHED_B))
    (OUT / "aera-1-card-datasheet.html").write_text(sheet)

    rows = ["# chip/RESULTS.md QPSK BER table, 150 realisations",
            "snr_db,ls_mmse_ber,neural_ber,equiv_gain_db"]
    rows += [f"{s},{b:.4e},{n:.4e},{g:.2f}"
             for s, b, n, g in zip(SNR, BASE, NEUR, GAIN_DB)]
    (OUT / "aera-1-ber.csv").write_text("\n".join(rows) + "\n")
    print("wrote poster + datasheet + ber.csv")


if __name__ == "__main__":
    main()
