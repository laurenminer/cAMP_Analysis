"""
Per-anchor-class CV comparison: for each anchor class, plot the CV of THAT
named neuron in each GFP recording where it's matched, alongside the CV of
the same named neuron in each experimental recording where it's matched.

Per panel:
  - grey dots = CV of this anchor class in GFP animals (one dot per GFP animal)
  - blue dots = CV of this anchor class in experimental animals
  - log y-axis, same scale across panels

Reads:
  - gfp_extracted/<code>/traces_array_F_Fmean.csv  (n_neurons, n_t) from Julia
  - gfp_extracted/<code>/roi_matches.csv           catalog -> trace col mapping
  - /storage/.../panneuralGFP_new/.../<code>_output/neuropal_label/labels.csv
  - tables/03_cv_per_neuron_per_animal.csv         experimental per-anchor CVs
  - tables/02_anchor_neurons.csv

Writes:
  - tables/05_gfp_cv_per_class.csv  (gfp_dataset, neuron_class, CV)
  - figures/14_per_anchor_gfp_class_matched.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"
GFP_DIR = OUT_DIR / "gfp_extracted"
GFP_SRC = Path(
    "/storage/fs/store1/shared/panneuralGFP_new/data_processed"
)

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


# --- 1. Per-GFP-dataset: compute CV of each named, matched neuron ---
gfp_rows = []
for d in sorted(GFP_DIR.iterdir()):
    if not d.is_dir():
        continue
    code = d.name
    traces_csv = d / "traces_array_F_Fmean.csv"
    rm_csv = d / "roi_matches.csv"
    labels_csv = GFP_SRC / f"{code}_output" / "neuropal_label" / "labels.csv"
    if not (traces_csv.exists() and rm_csv.exists() and labels_csv.exists()):
        print(f"  [{code}] missing files, skipping")
        continue
    traces = pd.read_csv(traces_csv, header=None).values   # (n_neurons, n_t)
    roi_map = pd.read_csv(rm_csv)
    labels = pd.read_csv(labels_csv)
    # join: each labels row -> trace col (1-indexed) -> CV
    merged = labels.merge(roi_map, left_on="ROI ID", right_on="catalog_idx",
                          how="left")
    merged = merged[merged["trace_col_1indexed"] > 0]
    merged = merged[merged["Neuron Class"] != "UNKNOWN"]
    # if multiple rows for same class, pick best-confidence
    merged = (merged.sort_values("registration_confidence", ascending=False)
              .drop_duplicates(subset="Neuron Class", keep="first"))
    for _, row in merged.iterrows():
        col = int(row["trace_col_1indexed"]) - 1
        if col < 0 or col >= traces.shape[0]:
            continue
        cv = cv_of_trace(traces[col, :])
        if np.isnan(cv):
            continue
        gfp_rows.append({
            "dataset_code": code,
            "neuron_class": row["Neuron Class"],
            "trace_col": col,
            "CV": cv,
            "label_confidence": int(row["Confidence"]),
            "registration_confidence": float(row["registration_confidence"]),
        })

gfp_df = pd.DataFrame(gfp_rows)
gfp_df.to_csv(TBL_DIR / "05_gfp_cv_per_class.csv", index=False)
n_gfp_datasets = gfp_df["dataset_code"].nunique()
print(f"\nGFP per-class CVs: {len(gfp_df)} rows across {n_gfp_datasets} "
      f"GFP animals, {gfp_df.neuron_class.nunique()} distinct classes")


# --- 2. Load anchor list + experimental per-class CV ---
anchors = pd.read_csv(TBL_DIR / "02_anchor_neurons.csv")
anchor_classes = anchors["neuron_class"].tolist()
exp = pd.read_csv(TBL_DIR / "03_cv_per_neuron_per_animal.csv")
exp = exp[exp.is_anchor]

print(f"\nMatched-class GFP coverage per anchor (sample):")
sample = (gfp_df[gfp_df.neuron_class.isin(anchor_classes)]
          .groupby("neuron_class").size().sort_values(ascending=False))
print(sample.head(15).to_string())


# --- 3. Per-anchor panel: GFP dots (matched class) + Exp dots ---
order = (exp.groupby("neuron_class")["CV"].median()
         .sort_values(ascending=False).index.tolist())

N_COLS = 7
N_ROWS = int(np.ceil(len(order) / N_COLS))
fig, axes = plt.subplots(N_ROWS, N_COLS,
                          figsize=(N_COLS * 2.0, N_ROWS * 1.7),
                          sharex=True, sharey=True)
axes_flat = axes.ravel()
rng = np.random.default_rng(0)

x_gfp, x_exp, x_jit = 0.0, 1.0, 0.15
for i, ax in enumerate(axes_flat):
    if i >= len(order):
        ax.axis("off"); continue
    cls = order[i]
    gfp_cls = gfp_df.loc[gfp_df.neuron_class == cls, "CV"].values
    exp_cls = exp.loc[exp.neuron_class == cls, "CV"].values

    gfp_jitter = rng.normal(x_gfp, x_jit / 2.5, size=len(gfp_cls))
    exp_jitter = rng.normal(x_exp, x_jit / 2.5, size=len(exp_cls))
    ax.scatter(gfp_jitter, gfp_cls, s=22, color="#666666", alpha=0.7,
                edgecolor="black", linewidth=0.3,
                label=f"GFP (n={len(gfp_cls)})")
    ax.scatter(exp_jitter, exp_cls, s=22, color="C0", alpha=0.85,
                edgecolor="black", linewidth=0.3,
                label=f"Exp (n={len(exp_cls)})")
    # Median bars
    if len(gfp_cls):
        m = float(np.median(gfp_cls))
        ax.plot([x_gfp - x_jit, x_gfp + x_jit], [m, m],
                color="#333333", lw=1.2)
    if len(exp_cls):
        m = float(np.median(exp_cls))
        ax.plot([x_exp - x_jit, x_exp + x_jit], [m, m],
                color="C3", lw=1.4)

    ax.set_xticks([x_gfp, x_exp])
    ax.set_xticklabels([f"GFP\n(n={len(gfp_cls)})",
                        f"Exp\n(n={len(exp_cls)})"], fontsize=6)
    ax.set_yscale("log")
    ax.set_title(cls, fontsize=8)
    ax.tick_params(axis="y", labelsize=6)
    ax.grid(axis="y", alpha=0.3, which="both")

for r in range(N_ROWS):
    axes[r, 0].set_ylabel("CV (log)", fontsize=7)

fig.suptitle(
    f"Per-anchor CV — matched neuron class: "
    f"GFP (grey) vs Experimental (blue).  "
    f"Each dot = same class in one animal.",
    fontsize=10, y=0.998,
)
fig.tight_layout(rect=[0, 0, 1, 0.985])
out = FIG_DIR / "14_per_anchor_gfp_class_matched.png"
fig.savefig(out, bbox_inches="tight", dpi=130)
plt.close(fig)
print(f"\nSaved {out}")
