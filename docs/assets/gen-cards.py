#!/usr/bin/env python3
"""
Generate the AERA-1 recruiting cards from measured data.

Why this exists: the first cards were generic dark-gradient art. These are
print-style (paper, ink, one accent) and every figure is plotted from the table
below rather than hand-placed, so the numbers cannot drift.

Legibility rules (learned the hard way):
  * no texture/noise overlay behind text -- it speckles glyph edges when scaled
  * nothing smaller than 12 px at the 1200x627 design size
  * no fractional CSS zoom anywhere; render at an integer device scale
  * no text-rendering:geometricPrecision / antialiased overrides, which thin
    the stems and make letters look chipped

Data source: chip/RESULTS.md, section "Link-level BER, QPSK" (150 independent
channel realisations, +/-1 s.e.). If those numbers change, change them here.

    python3 docs/assets/gen-cards.py
    ./scripts/render-cards.sh          # headless Chrome, 2x + 1x
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent

# --- measured data: chip/RESULTS.md, QPSK BER table -------------------------
SNR = [0, 5, 10, 15, 20]
BASE = [3.0113e-01, 1.5905e-01, 8.2455e-02, 3.8182e-02, 1.9980e-02]
NEUR = [2.7434e-01, 1.3994e-01, 6.9576e-02, 3.0607e-02, 1.5691e-02]
GAIN_DB = [0.73, 0.97, 1.10, 1.71, 1.87]

# --- palette ---------------------------------------------------------------
PAPER = "#f4f1e9"
INK = "#17140f"
VERM = "#b9300c"
GRAPH = "#5c574d"
HAIR = "#cfc8b8"


def ber_chart(w=486, h=271, l=64, r=18, t=24, b=56):
    """Log-scale BER vs SNR, measured LS+MMSE vs neural receiver."""
    import math

    lo, hi = 1.2e-2, 4.2e-1
    lx = lambda s: l + (s / 20.0) * (w - l - r)
    ly = lambda v: t + (1 - (math.log10(v) - math.log10(lo)) /
                        (math.log10(hi) - math.log10(lo))) * (h - t - b)

    p = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
         f'xmlns="http://www.w3.org/2000/svg" font-family="Menlo, ui-monospace, monospace">']

    for v, lbl in [(1.5e-2, "0.015"), (3e-2, "0.03"), (1e-1, "0.10"),
                   (3e-1, "0.30")]:
        y = ly(v)
        p.append(f'<line x1="{l}" y1="{y:.1f}" x2="{w-r}" y2="{y:.1f}" '
                 f'stroke="{HAIR}" stroke-width="1"/>')
        p.append(f'<text x="{l-12}" y="{y+5:.1f}" font-size="13" '
                 f'fill="{GRAPH}" text-anchor="end">{lbl}</text>')

    for s in SNR:
        x = lx(s)
        p.append(f'<line x1="{x:.1f}" y1="{h-b}" x2="{x:.1f}" y2="{h-b+7}" '
                 f'stroke="{GRAPH}" stroke-width="1.2"/>')
        p.append(f'<text x="{x:.1f}" y="{h-b+26}" font-size="13" '
                 f'fill="{GRAPH}" text-anchor="middle">{s}</text>')
    p.append(f'<text x="{(l+w-r)/2:.0f}" y="{h-12}" font-size="13" '
             f'fill="{GRAPH}" text-anchor="middle" letter-spacing="1.8">'
             f'SNR / dB</text>')
    p.append(f'<text x="12" y="{t-2}" font-size="13" fill="{GRAPH}" '
             f'letter-spacing="1.4">BER</text>')

    y20, x20, x18 = ly(NEUR[-1]), lx(20), lx(20 - 1.87)
    p.append(f'<line x1="{x20:.1f}" y1="{y20:.1f}" x2="{x18:.1f}" y2="{y20:.1f}" '
             f'stroke="{VERM}" stroke-width="1.4" stroke-dasharray="4 4"/>')
    p.append(f'<path d="M{x18+1:.1f} {y20:.1f} l8 -5 v10 z" fill="{VERM}"/>')
    p.append(f'<text x="{x18-9:.1f}" y="{y20-12:.1f}" font-size="15" '
             f'fill="{VERM}" text-anchor="end" font-weight="bold">+1.87 dB</text>')

    def series(vals, colour, dash, width, marker):
        pts = " ".join(f"{lx(s):.1f},{ly(v):.1f}" for s, v in zip(SNR, vals))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        out = [f'<polyline points="{pts}" fill="none" stroke="{colour}" '
               f'stroke-width="{width}" stroke-linejoin="round"{d}/>']
        if marker:
            for s, v in zip(SNR, vals):
                out.append(f'<circle cx="{lx(s):.1f}" cy="{ly(v):.1f}" r="4.4" '
                           f'fill="{PAPER}" stroke="{colour}" stroke-width="2"/>')
        return "".join(out)

    p.append(series(BASE, GRAPH, "6 5", 2.2, False))
    p.append(series(NEUR, VERM, None, 3, True))

    ly0 = t + 8
    p.append(f'<line x1="{l+14}" y1="{ly0}" x2="{l+42}" y2="{ly0}" '
             f'stroke="{GRAPH}" stroke-width="2.2" stroke-dasharray="6 5"/>')
    p.append(f'<text x="{l+50}" y="{ly0+5}" font-size="13" fill="{GRAPH}">'
             f'LS+MMSE</text>')
    p.append(f'<line x1="{l+14}" y1="{ly0+22}" x2="{l+42}" y2="{ly0+22}" '
             f'stroke="{VERM}" stroke-width="3"/>')
    p.append(f'<text x="{l+50}" y="{ly0+27}" font-size="13" fill="{VERM}" '
             f'font-weight="bold">AERA-1</text>')
    p.append("</svg>")
    return "".join(p)


def schedule(w=520, h=46):
    """The real attention-tile schedule: 8 score + 6 softmax + 8 output."""
    segs = [("SCORE", 8, INK), ("SOFTMAX", 6, VERM), ("OUTPUT", 8, GRAPH)]
    gap, n = 3, 22
    cw = (w - gap * (n - 1)) / n
    p = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
         f'xmlns="http://www.w3.org/2000/svg" font-family="Menlo, ui-monospace, monospace">']
    i = 0
    for name, count, colour in segs:
        x0 = i * (cw + gap)
        for k in range(count):
            p.append(f'<rect x="{x0 + k*(cw+gap):.1f}" y="0" width="{cw:.1f}" '
                     f'height="14" fill="{colour}" opacity="{0.92 if k == 0 else 0.7}"/>')
        span = count * cw + (count - 1) * gap
        p.append(f'<text x="{x0 + span/2:.1f}" y="{h-16}" font-size="11.5" '
                 f'fill="{GRAPH}" text-anchor="middle" letter-spacing="1.4">'
                 f'{name}</text>')
        p.append(f'<text x="{x0 + span/2:.1f}" y="{h-2}" font-size="13" '
                 f'fill="{INK}" text-anchor="middle">{count} cyc</text>')
        i += count
    p.append("</svg>")
    return "".join(p)


CHART = ber_chart()
SCHED = schedule()

STACK = ("SystemVerilog · Verilator · Yosys · ABC · sky130 HD · "
         "PyTorch · NumPy · Make · GitHub Actions")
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
  .top{display:flex;justify-content:space-between;align-items:baseline;
    border-bottom:2px solid __INK__;padding-bottom:11px}
  .brand{font-size:26px;font-weight:700;letter-spacing:6px}
  .meta{font-family:Menlo,monospace;font-size:12.5px;letter-spacing:1.1px;
    color:__GRAPH__;text-transform:uppercase}
  .stage{display:grid;grid-template-columns:556px 1fr;margin-top:26px}
  .left{padding-right:36px}
  h1{font-size:95px;line-height:.92;letter-spacing:-3px;font-weight:700;
    color:__VERM__;font-variant-numeric:tabular-nums}
  h1 span{font-size:40px;letter-spacing:0;margin-left:10px;font-weight:600}
  .kicker{margin-top:13px;font-size:21px;line-height:1.3;font-weight:600;
    letter-spacing:-.2px;max-width:500px}
  .kicker em{font-style:normal;color:__GRAPH__;font-weight:400}
  .stats{margin-top:18px;display:flex;gap:30px}
  .stat .v{font-size:29px;font-weight:700;letter-spacing:-.7px;
    font-variant-numeric:tabular-nums}
  .stat .l{font-family:Menlo,monospace;font-size:12.5px;line-height:1.35;
    color:__GRAPH__;margin-top:6px;max-width:152px}
  .roles{margin-top:15px;padding-top:10px;border-top:1px solid __HAIR__;
    font-family:Menlo,monospace;font-size:12.5px;line-height:1.62;
    color:#3d382f;letter-spacing:.1px;max-width:500px}
  .roles b{color:__VERM__;letter-spacing:1.4px}
  .right{padding-left:38px;border-left:1px solid __HAIR__}
  .cap{margin-top:14px;font-size:13px;line-height:1.5;color:#454036;
    max-width:486px}
  .cap b{color:__VERM__}
  .band{position:absolute;left:56px;right:56px;bottom:46px;
    border-top:2px solid __INK__;padding-top:12px;
    display:grid;grid-template-columns:1fr 336px;column-gap:32px}
  .lines{font-family:Menlo,monospace;font-size:12.5px;line-height:1.8;
    color:#3d382f;letter-spacing:.1px}
  .lines b{color:__VERM__;letter-spacing:1.4px}
  .lines .tags{color:__VERM__;letter-spacing:.5px}
  .cta{text-align:right;font-family:Menlo,monospace;font-size:12.5px;
    line-height:1.8;color:#3d382f;white-space:nowrap}
  .cta b{font-size:15px;color:__INK__;letter-spacing:.2px}
  .disc{position:absolute;left:56px;right:56px;bottom:16px;
    font-family:Menlo,monospace;font-size:11.5px;color:#847d6f;
    letter-spacing:.1px}
</style></head><body>
<div id="card">
  <div class="top">
    <div class="brand">AERA-1</div>
    <div class="meta">Open AI-native 6G PHY · receive tile · model → bit-exact RTL → measured area</div>
  </div>

  <div class="stage">
    <div class="left">
      <h1>+1.87<span>dB</span></h1>
      <div class="kicker">BER gain over LS+MMSE at 20 dB<br>
        <em>measured · 150 independent channel realisations</em></div>
      <div class="stats">
        <div class="stat"><div class="v">1.28 M</div>
          <div class="l">RTL outputs, 0 mismatches</div></div>
        <div class="stat"><div class="v">22</div>
          <div class="l">cycles per attention window</div></div>
        <div class="stat"><div class="v">0.686 mm²</div>
          <div class="l">sky130 HD, measured flow</div></div>
      </div>
      <div class="roles">
        <b>OPEN ROLES</b> &nbsp;RTL / verification (priority) · physical design · ML + PHY<br>
        5–8 h/week · remote · 12 weeks · volunteer, knowledge-sharing
      </div>
    </div>

    <div class="right">
      __CHART__
      <div class="cap">QPSK, link-level OFDM. Attention schedule is
      cycle-exact: <b>8 score + 6 softmax + 8 output</b>. Error bars are
      smaller than the markers.</div>
    </div>
  </div>

  <div class="band">
    <div class="lines">
      <b>STACK</b> &nbsp;__STACK__<br>
      <b>STAGES</b> &nbsp;4-line email → 20-min call → 4-hour task → two-week trial<br>
      <span class="tags">__TAGS__</span>
    </div>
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
    font-family:"Helvetica Neue","Segoe UI",Arial,sans-serif}
  .band{background:__INK__;color:__PAPER__;padding:16px 44px 14px;
    display:flex;justify-content:space-between;align-items:baseline}
  .band .n{font-size:29px;font-weight:700;letter-spacing:8px}
  .band .t{font-family:Menlo,monospace;font-size:11.5px;letter-spacing:1.2px;
    text-align:right;line-height:1.6;opacity:.9}
  .body{padding:20px 44px 0;display:grid;grid-template-columns:1fr 1fr;gap:36px}
  .col h2{font-family:Menlo,monospace;font-size:12px;letter-spacing:2.2px;
    color:__VERM__;text-transform:uppercase;border-bottom:1px solid __INK__;
    padding-bottom:7px;margin-bottom:11px}
  table{width:100%;border-collapse:collapse;font-family:Menlo,monospace;
    font-size:12px;margin-bottom:16px}
  td{padding:5px 0;border-bottom:1px solid __HAIR__;vertical-align:baseline}
  td.k{color:__GRAPH__;width:54%}
  td.v{text-align:right;font-weight:bold}
  .note{font-family:Menlo,monospace;font-size:12px;color:#5a5448;line-height:1.55}
  .note b{color:__INK__}
  .big{font-size:62px;font-weight:700;letter-spacing:-2px;line-height:.95;
    color:__VERM__;font-variant-numeric:tabular-nums}
  .sub{font-size:14px;line-height:1.45;color:#3d382f;margin-top:11px}
  .sub b{color:__INK__}
  .foot{position:absolute;left:44px;right:44px;bottom:26px;
    border-top:2px solid __INK__;padding-top:10px;display:flex;
    justify-content:space-between;align-items:flex-end;gap:20px}
  .tags{font-family:Menlo,monospace;font-size:11.5px;color:__VERM__;
    letter-spacing:.6px;line-height:1.7;max-width:660px}
  .cta{text-align:right;font-family:Menlo,monospace;font-size:11.5px;
    line-height:1.7;color:#3d382f;white-space:nowrap}
  .cta b{color:__INK__;font-size:13.5px}
  .disc{position:absolute;left:44px;bottom:6px;font-family:Menlo,monospace;
    font-size:11px;color:#847d6f}
  .kv{display:flex;gap:26px;margin-top:9px}
  .kv div{flex:1}
  .kv .l{font-family:Menlo,monospace;font-size:11px;letter-spacing:1.2px;
    color:__GRAPH__;margin-bottom:3px}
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
      <div style="margin-top:12px">__CHART__</div>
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
        <tr><td class="k">LUT-sharing variant</td><td class="v">rejected (below)</td></tr>
      </table>
      <h2>Negative result, kept</h2>
      <div class="note">Time-sharing the exp/reciprocal LUTs saved <b>8.9 %</b>
      area for <b>1.8×</b> the cycles — 40 vs 22 — and needs 4 tiles instead of 2
      at the target throughput. Area × time is <b>69 % worse</b>. Reported as a
      loss; the earlier “LUTs dominate area” claim is retired.</div>
      <h2 style="margin-top:13px">Schedule</h2>
      <div style="margin-top:7px">__SCHED__</div>
      <div class="kv">
        <div><div class="l">ROLES</div><div class="x">RTL / verif first</div></div>
        <div><div class="l">WEEKLY</div><div class="x">5–8 h · 12 wks</div></div>
        <div><div class="l">TERMS</div><div class="x">volunteer</div></div>
      </div>
    </div>
  </div>

  <div class="foot">
    <div class="tags">__TAGS__<br>
      <span style="color:#3d382f">STACK &nbsp;__STACK__</span></div>
    <div class="cta">apply by email — 4 lines<br><b>mayankjain1815@gmail.com</b><br>
      subject: AERA-1 — &lt;role&gt; · NVIDIA 6G Developer Program members only</div>
  </div>
  <div class="disc">Independent project using NVIDIA Aerial / NGC and open PDKs. Not an NVIDIA role, not an employment offer.</div>
</div>
</body></html>
"""


def fill(tpl, chart=CHART, sched=SCHED):
    return (tpl.replace("__PAPER__", PAPER).replace("__INK__", INK)
               .replace("__VERM__", VERM).replace("__GRAPH__", GRAPH)
               .replace("__HAIR__", HAIR).replace("__CHART__", chart)
               .replace("__SCHED__", sched).replace("__STACK__", STACK)
               .replace("__TAGS__", TAGS))


def main():
    (OUT / "aera-1-card-poster.html").write_text(fill(CARD_A))
    (OUT / "aera-1-card-datasheet.html").write_text(
        fill(CARD_B, chart=ber_chart(w=506, h=268), sched=schedule(w=506)))

    rows = ["# chip/RESULTS.md QPSK BER table, 150 realisations",
            "snr_db,ls_mmse_ber,neural_ber,equiv_gain_db"]
    rows += [f"{s},{b:.4e},{n:.4e},{g:.2f}"
             for s, b, n, g in zip(SNR, BASE, NEUR, GAIN_DB)]
    (OUT / "aera-1-ber.csv").write_text("\n".join(rows) + "\n")
    print("wrote poster + datasheet + ber.csv")


if __name__ == "__main__":
    main()
