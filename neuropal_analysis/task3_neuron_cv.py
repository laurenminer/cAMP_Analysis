"""
Task 3: coefficient of variation per neuron, per animal.

For each of the 8 neuropal-bearing animals, compute CV = std/mean of the
F/F_mean trace for every matched-named neuron. Tabulate the full set, then
focus the visualization on the 70 anchor neurons (matched in >= 4 of 8 animals)
from Task 2.

GFP comparison is stubbed: `cv_for_gfp_dataset(h5_path)` returns per-neuron CVs
on whatever H5 you point at. Once the GFP data is located, we overlay its
distribution as a shaded band on the anchor strip plot.

Outputs (tables/, figures/):
  - tables/03_cv_per_neuron_per_animal.csv   row per (animal, neuron_class)
  - figures/09_cv_per_anchor_classwise.png   strip plot, anchors only
  - figures/10_cv_vs_mean.png                log-log scatter, all matched
"""

# %% Cell 1 — imports & config
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import neuropal_utils as nu

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"
SKIP_FRAMES = 5   # drop transient at start
CV_LOW_FLAG = 1e-3
CV_HIGH_FLAG = 5.0


# %% Cell 2 — CV computation utilities
def cv_of_trace(x: np.ndarray, skip: int = SKIP_FRAMES) -> tuple[float, float, float, int]:
    """Returns (CV, mean, std, n_frames_used) for one trace.
    Drops the first `skip` frames and any NaNs."""
    if x is None:
        return np.nan, np.nan, np.nan, 0
    x = x[skip:]
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return np.nan, np.nan, np.nan, len(x)
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    if mu <= 0:
        return np.nan, mu, sd, len(x)
    return sd / mu, mu, sd, len(x)


def cv_for_gfp_dataset(h5_path: str) -> pd.DataFrame:
    """STUB: compute per-neuron CV for a GFP control H5.
    Returns DataFrame with columns: trace_col, CV, mean_F, std_F, n_frames.
    Call this once the GFP H5 path is known and feed the result into the
    overlay below.
    """
    rows = []
    with h5py.File(h5_path, "r") as f:
        if "gcamp/traces_array_F_Fmean" in f:
            F = f["gcamp/traces_array_F_Fmean"][...].astype(float)
        else:
            F = f["gcamp/trace_array"][...].astype(float)
    for col in range(F.shape[1]):
        cv, mu, sd, n = cv_of_trace(F[:, col])
        rows.append({"trace_col": col, "CV": cv, "mean_F": mu,
                     "std_F": sd, "n_frames": n})
    return pd.DataFrame(rows)


# %% Cell 3 — load anchors + iterate animals
anchors = pd.read_csv(TBL_DIR / "02_anchor_neurons.csv")
anchor_classes = set(anchors["neuron_class"])
print(f"Loaded {len(anchor_classes)} anchor neuron classes from Task 2.")

census = pd.read_csv(TBL_DIR / "02_neuropal_census.csv")
neuropal_codes = census.loc[census.has_neuropal, "dataset_code"].tolist()
print(f"Neuropal-bearing animals: {len(neuropal_codes)}")
print(f"  {neuropal_codes}")

rows = []
for code in neuropal_codes:
    ds = nu.load_neuropal_dataset(code)
    F = ds.raw_F_over_Fmean
    matched = nu.matched_named_neurons(ds)
    # For each matched class, take the row with highest registration confidence
    # (i.e. the best matched candidate when a class has multiple entries).
    matched_best = (matched.sort_values("registration_confidence", ascending=False)
                    .drop_duplicates(subset="neuron_class", keep="first"))
    print(f"  [{code}] T={ds.T}, N={ds.N}, "
          f"matched-named={len(matched)} → unique classes={len(matched_best)}")
    for _, row in matched_best.iterrows():
        col = int(row["trace_col"])
        cv, mu, sd, n = cv_of_trace(F[:, col])
        rows.append({
            "dataset_code": code,
            "neuron_class": row["neuron_class"],
            "is_anchor": row["neuron_class"] in anchor_classes,
            "trace_col": col,
            "n_frames_used": n,
            "mean_F": mu,
            "std_F": sd,
            "CV": cv,
            "label_confidence": int(row["label_confidence"]),
            "registration_confidence": float(row["registration_confidence"]),
        })

cv_df = pd.DataFrame(rows)
cv_df.to_csv(TBL_DIR / "03_cv_per_neuron_per_animal.csv", index=False)
print(f"\nWrote {TBL_DIR/'03_cv_per_neuron_per_animal.csv'}  ({len(cv_df)} rows)")


# %% Cell 4 — sanity flags
flag_low = cv_df.CV < CV_LOW_FLAG
flag_high = cv_df.CV > CV_HIGH_FLAG
print(f"\nSanity flags:")
print(f"  CV < {CV_LOW_FLAG}: {int(flag_low.sum())} rows")
print(f"  CV > {CV_HIGH_FLAG}: {int(flag_high.sum())} rows")
if flag_high.any():
    print("  (CV > 5 examples):")
    print(cv_df[flag_high].head(5).to_string(index=False))


# %% Cell 5 — anchor-only strip plot, ordered by median CV
anchor_only = cv_df[cv_df.is_anchor].copy()
order = (anchor_only.groupby("neuron_class")["CV"]
         .median().sort_values(ascending=False).index.tolist())
print(f"\nAnchor strip-plot: {len(order)} classes, "
      f"{len(anchor_only)} (animal, anchor) points")

fig, ax = plt.subplots(figsize=(9, max(8, 0.18 * len(order))))
class_to_y = {c: i for i, c in enumerate(order)}
jitter = np.random.default_rng(0).normal(0, 0.12, size=len(anchor_only))
ys = np.array([class_to_y[c] for c in anchor_only["neuron_class"]]) + jitter
ax.scatter(anchor_only["CV"], ys, s=14, alpha=0.7, color="C0",
           edgecolor="none")
# median bars
medians = anchor_only.groupby("neuron_class")["CV"].median()
for c, m in medians.items():
    y = class_to_y[c]
    ax.plot([m, m], [y - 0.35, y + 0.35], color="C3", lw=1.5)
ax.set_yticks(np.arange(len(order)))
ax.set_yticklabels(order, fontsize=6)
ax.invert_yaxis()
ax.set_xlabel("CV = std(F/F_mean) / mean(F/F_mean)")
ax.set_title(f"CV per anchor neuron across {len(neuropal_codes)} animals "
             f"(red bars = median; dots jittered for visibility)")
ax.grid(axis="x", alpha=0.3)
ax.set_xscale("log")
fig.tight_layout()
out = FIG_DIR / "09_cv_per_anchor_classwise.png"
fig.savefig(out, bbox_inches="tight", dpi=120)
plt.close(fig)
print(f"Saved {out}")


# %% Cell 6 — CV vs mean scatter, log-log, all matched-named
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(cv_df.mean_F, cv_df.CV, s=10, alpha=0.5, color="C0",
           edgecolor="none", label="all matched-named")
anc_pts = cv_df[cv_df.is_anchor]
ax.scatter(anc_pts.mean_F, anc_pts.CV, s=12, alpha=0.8, color="C3",
           edgecolor="none", label=f"anchors (N={len(anc_pts)})")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("mean F/F_mean (log)")
ax.set_ylabel("CV (log)")
ax.set_title("CV vs mean per (animal, named neuron)")
ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
out2 = FIG_DIR / "10_cv_vs_mean.png"
fig.savefig(out2, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"Saved {out2}")


# %% Cell 7 — printable summary of anchors
summary = (anchor_only.groupby("neuron_class")
           .agg(n_animals=("CV", "size"),
                median_CV=("CV", "median"),
                min_CV=("CV", "min"),
                max_CV=("CV", "max"))
           .sort_values("median_CV", ascending=False))
summary.to_csv(TBL_DIR / "03_anchor_cv_summary.csv")
print(f"\nTop-15 anchors by median CV:")
print(summary.head(15).to_string())
print(f"\nBottom-10 anchors by median CV (motion-suspect candidates):")
print(summary.tail(10).to_string())
