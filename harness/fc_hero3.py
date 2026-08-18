#!/usr/bin/env python3
"""Hero v3: adds the delivered-error TARGET map column (internal-review request)
and a shared color scale for the direct-error and target maps per row.

Columns: input x | shipped C(x) | orbit member | orbit disagreement U |
direct-error map | delivered error (target).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

RUNS = Path("/app/fc-pilot/runs")
AN = Path("/app/fc-pilot/analysis")
FIG = Path("/app/fc-pilot/figs")
TIER = "codlite_0_0039"
PICKS = ["000000090284", "000000315492"]

maps = np.load(AN / "hero_token_maps.npz")
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8,
    "font.family": "serif", "mathtext.fontset": "cm"})
fig, axes = plt.subplots(len(PICKS), 6, figsize=(7.1, 1.30 * len(PICKS)))
titles = ["input $x$", "shipped $C(x)$", "orbit member",
          "orbit disagreement $U$", "direct-error map", "delivered error"]
for r, im in enumerate(PICKS):
    d = RUNS / TIER / im
    bdir, tgt = maps[f"{im}_Bdir"], maps[f"{im}_target"]
    vmax = max(bdir.max(), tgt.max())
    panels = [
        ("img", np.asarray(Image.open(d / "input_original.png")), None),
        ("img", np.asarray(Image.open(d / "recon_original.png")), None),
        ("img", np.asarray(Image.open(d / "recon_gauss1.png")), None),
        ("map", maps[f"{im}_U"], None),
        ("map", bdir, vmax),
        ("map", tgt, vmax),
    ]
    for c, (kind, p, vm) in enumerate(panels):
        ax = axes[r, c]
        if kind == "img":
            ax.imshow(p)
        else:
            up = np.kron(p, np.ones((32, 32)))
            ax.imshow(up, cmap="inferno", vmin=0,
                      vmax=vm if vm is not None else None)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if r == 0:
            ax.set_title(titles[c], fontsize=8.2)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "fig2_hero_maps.pdf", bbox_inches="tight", pad_inches=0.03, dpi=200)
print("hero v3 done")
