"""
For each anchor neuron class, plot its experimental CV distribution
side-by-side with the GFP CV distribution. Lets you eyeball whether the
experimental dots sit ABOVE the GFP cloud (real signal) or INSIDE it
(motion-floor).

Reads:
  - tables/03_cv_per_neuron_per_animal.csv (per-animal anchor CVs)
  - tables/04_gfp_cv_per_neuron.csv         (all GFP CVs)
  - tables/02_anchor_neurons.csv            (the 70 anchors)

Writes:
  - figures/13_per_anchor_gfp_vs_exp.png    grid of mini-panels, one per anchor
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"

gfp = pd.read_csv(TBL_DIR / "04_gfp_cv_per_neuron.csv")
cv_df = pd.read_csv(TBL_DIR / "03_cv_per_neuron_per_animal.csv")
anchors = pd.read_csv(TBL_DIR / "02_anchor_neurons.csv")
anchor_classes = anchors["neuron_class"].tolist()
exp = cv_df[cv_df.is_anchor].copy()

gfp_cvs = gfp["CV"].values
gfp_p25 = float(np.percentile(gfp_cvs, 25))
gfp_p50 = float(np.percentile(gfp_cvs, 50))
gfp_p75 = float(np.percentile(gfp_cvs, 75))
print(f"GFP percentiles: p25={gfp_p25:.3f}, p50={gfp_p50:.3f}, p75={gfp_p75:.3f}")

# Order anchors by median experimental CV (descending = most signal-like first)
order = (exp.groupby("neuron_class")["CV"].median()
         .sort_values(ascending=False).index.tolist())

# Layout: 10 rows x 7 cols = 70 panels (matches our anchor count)
N_COLS = 7
N_ROWS = int(np.ceil(len(order) / N_COLS))
fig, axes = plt.subplots(N_ROWS, N_COLS,
                          figsize=(N_COLS * 2.0, N_ROWS * 1.6),
                          sharex=True, sharey=True)
axes_flat = axes.ravel()

rng = np.random.default_rng(0)
x_gfp = 0.0
x_exp = 1.0
x_jit = 0.25  # jitter width

# Precompute GFP jitter (same for every panel since GFP is shared)
gfp_jitter = rng.normal(x_gfp, x_jit / 3, size=len(gfp_cvs))

for i, ax in enumerate(axes_flat):
    if i >= len(order):
        ax.axis("off")
        continue
    cls = order[i]
    exp_cvs = exp.loc[exp.neuron_class == cls, "CV"].values
    exp_jitter = rng.normal(x_exp, x_jit / 3, size=len(exp_cvs))
    # GFP cloud, faint grey
    ax.scatter(gfp_jitter, gfp_cvs, s=1.2, color="#888888",
                alpha=0.25, edgecolor="none")
    # Experimental dots, blue
    ax.scatter(exp_jitter, exp_cvs, s=22, color="C0", alpha=0.9,
                edgecolor="black", linewidth=0.4)
    # Median lines
    ax.plot([x_gfp - x_jit, x_gfp + x_jit],
            [gfp_p50, gfp_p50], color="#333333", lw=1.0)
    if len(exp_cvs) > 0:
        med_exp = float(np.median(exp_cvs))
        ax.plot([x_exp - x_jit, x_exp + x_jit],
                [med_exp, med_exp], color="C3", lw=1.2)
    ax.set_xticks([x_gfp, x_exp])
    ax.set_xticklabels(["GFP", "Exp"], fontsize=7)
    ax.set_yscale("log")
    ax.set_title(cls, fontsize=8)
    ax.tick_params(axis="y", labelsize=6)
    ax.grid(axis="y", alpha=0.3, which="both")

# Only left column gets y-label
for r in range(N_ROWS):
    axes[r, 0].set_ylabel("CV (log)", fontsize=7)

fig.suptitle(
    f"Per-anchor CV: GFP cloud (grey, n=4131 across 25 recordings) "
    f"vs experimental dots (blue, n=4-8 animals/anchor).\n"
    f"Grey line = GFP median ({gfp_p50:.2f}); red line = anchor's experimental median.",
    fontsize=10, y=0.998,
)
fig.tight_layout(rect=[0, 0, 1, 0.985])
out = FIG_DIR / "13_per_anchor_gfp_vs_exp.png"
fig.savefig(out, bbox_inches="tight", dpi=130)
plt.close(fig)
print(f"\nSaved {out}")
