"""
Task 3 extension: compute per-neuron CV across all extracted GFP datasets,
build the motion-floor distribution, overlay it on the anchor strip plot,
and flag anchors whose CV is indistinguishable from motion artifact.

Reads:
  - neuropal_analysis/gfp_extracted/<code>/traces_array_F_Fmean.csv
    (Julia row-major: rows = neurons, columns = timepoints)
  - tables/03_cv_per_neuron_per_animal.csv  (from task3_neuron_cv.py)
  - tables/02_anchor_neurons.csv

Writes:
  - tables/04_gfp_cv_per_neuron.csv       all per-neuron CVs from GFP recordings
  - tables/04_gfp_cv_summary.csv          per-dataset summary stats
  - tables/04_anchor_cv_with_gfp_flag.csv anchors annotated with GFP comparison
  - figures/11_cv_anchors_with_gfp_band.png  strip plot + GFP band
  - figures/12_gfp_cv_distribution.png       GFP CV histogram (motion-floor view)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"
GFP_DIR = OUT_DIR / "gfp_extracted"

SKIP_FRAMES = 5


def cv_of_trace(x: np.ndarray, skip: int = SKIP_FRAMES) -> float:
    x = x[skip:]
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return np.nan
    mu = float(np.mean(x))
    if mu <= 0:
        return np.nan
    return float(np.std(x, ddof=1)) / mu


# --- 1. Iterate GFP extracted CSVs, compute per-neuron CV ---
gfp_rows = []
summary_rows = []
gfp_codes = sorted([p.name for p in GFP_DIR.iterdir() if p.is_dir()])
print(f"Found {len(gfp_codes)} GFP datasets in {GFP_DIR}")

for code in gfp_codes:
    csv = GFP_DIR / code / "traces_array_F_Fmean.csv"
    if not csv.exists():
        print(f"  [{code}] missing CSV, skipping")
        continue
    # Julia writes (n_neurons, n_timepoints). Read row-major.
    arr = pd.read_csv(csv, header=None).values
    n_neurons, n_t = arr.shape
    cvs = []
    for j in range(n_neurons):
        cv = cv_of_trace(arr[j, :])
        if not np.isnan(cv):
            cvs.append(cv)
            gfp_rows.append({"dataset_code": code, "neuron_idx": j, "CV": cv})
    if cvs:
        summary_rows.append({
            "dataset_code": code, "n_neurons": n_neurons, "n_timepoints": n_t,
            "n_valid_CV": len(cvs),
            "median_CV": float(np.median(cvs)),
            "mean_CV": float(np.mean(cvs)),
            "p05_CV": float(np.percentile(cvs, 5)),
            "p95_CV": float(np.percentile(cvs, 95)),
        })
        print(f"  [{code}] n={n_neurons}  median CV = {np.median(cvs):.3f}  "
              f"p5-p95 = [{np.percentile(cvs, 5):.3f}, {np.percentile(cvs, 95):.3f}]")

gfp_df = pd.DataFrame(gfp_rows)
gfp_df.to_csv(TBL_DIR / "04_gfp_cv_per_neuron.csv", index=False)
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(TBL_DIR / "04_gfp_cv_summary.csv", index=False)
print(f"\nWrote {len(gfp_df)} per-neuron CVs across {len(summary_df)} GFP datasets")

# --- 2. Pool GFP CVs across datasets; compute global motion-floor band ---
all_cvs = gfp_df["CV"].values
gfp_p5 = float(np.percentile(all_cvs, 5))
gfp_p50 = float(np.percentile(all_cvs, 50))
gfp_p95 = float(np.percentile(all_cvs, 95))
print(f"\nGFP pooled CV: p5={gfp_p5:.3f}, p50={gfp_p50:.3f}, p95={gfp_p95:.3f}  "
      f"(n = {len(all_cvs)})")

# --- 3. Histogram of GFP CVs ---
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(all_cvs, bins=80, color="#888888", edgecolor="black", linewidth=0.3)
for q, label, color in [(gfp_p5, "p5", "C2"),
                         (gfp_p50, "p50", "C3"),
                         (gfp_p95, "p95", "C2")]:
    ax.axvline(q, color=color, lw=1, ls="--", label=f"{label} = {q:.3f}")
ax.set_xlabel("CV (F/F_mean)")
ax.set_ylabel("# neurons (pooled across GFP datasets)")
ax.set_title(f"GFP CV distribution — motion-only floor\n"
             f"n = {len(all_cvs)} neurons across {len(summary_df)} GFP recordings")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "12_gfp_cv_distribution.png", bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"Saved figures/12_gfp_cv_distribution.png")

# --- 4. Anchor strip plot WITH GFP band overlay ---
cv_df = pd.read_csv(TBL_DIR / "03_cv_per_neuron_per_animal.csv")
anchor_only = cv_df[cv_df.is_anchor].copy()
order = (anchor_only.groupby("neuron_class")["CV"]
         .median().sort_values(ascending=False).index.tolist())

fig, ax = plt.subplots(figsize=(9, max(8, 0.18 * len(order))))
class_to_y = {c: i for i, c in enumerate(order)}

# GFP band (p5–p95)
ax.axvspan(gfp_p5, gfp_p95, color="#888888", alpha=0.18,
           label=f"GFP p5–p95 ({gfp_p5:.3f}–{gfp_p95:.3f})")
ax.axvline(gfp_p50, color="#444444", lw=0.7, ls="--",
           label=f"GFP median ({gfp_p50:.3f})")

# Experimental dots
jitter = np.random.default_rng(0).normal(0, 0.12, size=len(anchor_only))
ys = np.array([class_to_y[c] for c in anchor_only["neuron_class"]]) + jitter
ax.scatter(anchor_only["CV"], ys, s=14, alpha=0.7, color="C0",
           edgecolor="none", label="anchors (experimental)")

# Medians
medians = anchor_only.groupby("neuron_class")["CV"].median()
for c, m in medians.items():
    y = class_to_y[c]
    ax.plot([m, m], [y - 0.35, y + 0.35], color="C3", lw=1.5)

ax.set_yticks(np.arange(len(order)))
ax.set_yticklabels(order, fontsize=6)
ax.invert_yaxis()
ax.set_xlabel("CV = std(F/F_mean) / mean(F/F_mean)")
ax.set_title(f"Anchor CV vs GFP motion floor "
             f"(N={len(cv_df['dataset_code'].unique())} experimental, "
             f"{len(summary_df)} GFP)")
ax.legend(fontsize=8, loc="upper right")
ax.set_xscale("log")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "11_cv_anchors_with_gfp_band.png",
            bbox_inches="tight", dpi=120)
plt.close(fig)
print(f"Saved figures/11_cv_anchors_with_gfp_band.png")

# --- 5. Flag anchors whose CV distribution falls inside the GFP band ---
# Criterion: median anchor CV <= GFP p95 (i.e. typical animal's value is
# inside the motion-only range; can't reject motion-floor hypothesis).
flag_rows = []
for c in order:
    cvs_c = anchor_only.loc[anchor_only.neuron_class == c, "CV"].values
    median_c = float(np.median(cvs_c))
    frac_above_gfp_p95 = float(np.mean(cvs_c > gfp_p95))
    frac_above_gfp_p50 = float(np.mean(cvs_c > gfp_p50))
    flag_rows.append({
        "neuron_class": c, "n_animals": len(cvs_c),
        "median_anchor_CV": median_c,
        "frac_above_gfp_p50": frac_above_gfp_p50,
        "frac_above_gfp_p95": frac_above_gfp_p95,
        "gfp_drop": median_c <= gfp_p95,    # primary drop criterion
        "gfp_keep_strong": frac_above_gfp_p95 >= 0.5,  # majority above noise
    })
flag_df = pd.DataFrame(flag_rows)
flag_df.to_csv(TBL_DIR / "04_anchor_cv_with_gfp_flag.csv", index=False)

n_drop = int(flag_df["gfp_drop"].sum())
n_keep_strong = int(flag_df["gfp_keep_strong"].sum())
print(f"\nAnchors flagged for drop (median ≤ GFP p95): {n_drop} of {len(flag_df)}")
print(f"Anchors with majority of animals above GFP p95: {n_keep_strong}")
print("\nDropped anchors:")
print(flag_df[flag_df.gfp_drop][["neuron_class", "median_anchor_CV",
                                  "frac_above_gfp_p95"]]
      .to_string(index=False))
