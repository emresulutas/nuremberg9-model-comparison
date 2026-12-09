# blk16 maps (evidence, Grad-CAM, attention)

Made by `nuremberg-7/experiments/01_churro_probe/explain_blk16.py`; redrawn without GPU by `redraw_blk16.py`.
One picture per scribe: `blk16_S<id>.png`. For every line three blocks (one per method). In each block the
line is shown with the **top 15 % of patches in yellow** ("the model looked / pushed here") and under it
the plain map as a thin strip (evidence: blue = towards the other scribe, red = towards the predicted one;
Grad-CAM and attention: dark = low, bright = high).

- **evidence** (exact): contribution of every patch to (predicted scribe minus runner-up / true scribe).
- **Grad-CAM**: gradient of the same score with respect to the output of block 8 (through blocks 9-16 and the
  head), channel-weighted, positive part only.
- **attention received**: how much attention block 16 pays to each patch on average (all queries, all heads).
  Independent of the head, identical for `plain` and `weighted`.

`ink_overlap.png` / `ink_overlap.json`: of the top 20 % patches of each map, what share lies on ink; the dashed
line is the share of ink patches in the whole line (what random patches would give).
`check.json`: numerical checks and the older `ink_correlation`. `maps.npz` + `maps_meta.json`: the raw maps
and line images, so figures can be redrawn on any machine.
Lines are the most confident correct / wrong test lines of the plain run, the same lines for both heads.
