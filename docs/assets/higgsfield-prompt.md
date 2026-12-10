# Higgsfield prompt for the AERA-1 card render

Purpose: produce the **art only**. All text is composited afterwards in
`aera-1-card-photoreal.html`, so a model that mangles "0.686 mm²" cannot break
the card.

## Settings

| Field | Value | Why |
|---|---|---|
| Model | **Nano Banana Pro** (fall back to Nano Banana 3 / 2.1) | best at coherent geometry and lighting |
| Aspect ratio | **16:9** (or 1.91:1 if offered) | 1200×627 is 1.91:1; crop the sides slightly |
| Quality | **2K** | 4K is wasted under a 2400 px export |
| References | **none** | a reference card makes the model copy its flat typography |
| Batch | 1 | review before spending more |

## Prompt (copy verbatim)

```
Photorealistic 3D product render of a futuristic AI baseband chip for 6G, hero
shot, three-quarter isometric view looking down at about 40 degrees.

Subject: a dark silicon die on a black ceramic package, sitting on a dark
reflective surface. Etched into the die is a glowing 8x8 attention heatmap grid
in cyan, fading toward the edges, with dense micro-circuit traces and fine gold
bond wires running to the package edge. A thin translucent glass layer floats
just above the die.

Around it: a floating holographic panel with a row of soft glowing bars, a
scatter of small lime-green constellation points, and delicate OFDM waveform
ribbons drifting in the haze.

Lighting: strong volumetric cyan rim light from the back right, a soft lime
accent from the lower left, deep navy-black background with light atmospheric
haze and a few tiny dust particles, shallow depth of field, crisp specular
highlights on the die edge, octane render quality, ultra detailed, high
contrast, premium technology advertising photography.

Composition: the chip and all effects occupy the RIGHT two-thirds of the frame.
The LEFT third is clean, dark and empty, with no objects.

Absolutely no text, no letters, no numbers, no logos, no watermarks.
```

## Why these clauses exist

- **"LEFT third is clean, dark and empty"** — the card puts the wordmark and the
  four numbers there. Without this the model fills the frame and the type has
  nowhere to sit.
- **"no text, no letters, no numbers"** — the model will otherwise invent
  plausible-looking specs that are false. The card's numbers must be ours.
- **"dark reflective surface", "volumetric rim light"** — this is what makes it
  read as a render rather than a flat illustration.
- **16:9 not 1:1** — a square render forces a hard crop through the chip.

## After generating

1. Download the **highest resolution** version (not the preview thumbnail).
2. Save it as `~/Downloads/aera-1-render.png` (any of .png/.jpg/.webp is fine).
3. Tell me it is there.

Then:

```sh
scripts/render-photoreal-card.sh ~/Downloads/aera-1-render.png
```

builds `docs/assets/aera-1-recruiting.png` (2400×1254) and the 1200×627 copy.
The script prints the art's pixel size and refuses anything under 1200 px wide.

## If the render is close but not right

Regenerate with one change at a time, in this order: camera angle, left-side
emptiness, lighting colour. Do not add "more detail" - it fills the left third.
