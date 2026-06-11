"""
Run Phase A on every _output dataset and aggregate to identify behavioral
features that consistently predict the per-animal neural HMM state.

For each dataset:
- fit a 2-state PCA-Gaussian-HMM on the neural data
- build the same ~252-feature library
- run the univariate threshold sweep + AUC

Then aggregate: per-feature stats across animals (median, min, max, std of AUC),
identifying both UNIVERSAL predictors (high min AUC) and animal-specific winners.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import cohen_kappa_score, roc_auc_score

import alignment_utils as au
import feature_library as fl

DATA_ROOT = Path(
    "/store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed"
)
OUT_ROOT = Path(__file__).resolve().parent
RNG_SEED = 0
K = 3
N_PCS = 10
THRESHOLD_QUANTILES = np.arange(5, 100, 5)
FORCE_RECOMPUTE = False    # set True to re-run even if CSV exists


def best_threshold_kappa(x, y, quantiles_pct):
    mask = ~np.isnan(x)
    if mask.sum() < 50:
        return np.nan, np.nan
    xv, yv = x[mask], y[mask]
    qs = np.percentile(xv, quantiles_pct)
    bk = -1.0
    bt = np.nan
    for q in qs:
        above = (xv > q).astype(int)
        if len(np.unique(above)) < 2:
            continue
        for flip in (False, True):
            pred = 1 - above if flip else above
            k = cohen_kappa_score(pred, yv)
            if k > bk:
                bk, bt = float(k), float(q)
    return bk, bt


def auc_binary(x, y):
    mask = ~np.isnan(x)
    if mask.sum() < 50 or len(np.unique(y[mask])) < 2:
        return np.nan
    a = roc_auc_score(y[mask], x[mask])
    return float(max(a, 1 - a))


def run_phase_A(code: str, h5: Path) -> pd.DataFrame | None:
    out_dir = OUT_ROOT / code / "behavior_search"
    out_csv = out_dir / "A3_univariate_full_ranking.csv"
    if out_csv.exists() and not FORCE_RECOMPUTE:
        return pd.read_csv(out_csv)
    ds = au.load_dataset(h5)
    neural_states, _ = au.fit_neural_hmm(
        ds.traces, n_states=2, n_pcs=N_PCS, random_state=RNG_SEED
    )
    y = neural_states.astype(int)
    features, _ = fl.build_feature_library(ds, h5, random_state=RNG_SEED)
    rows = []
    for col in features.columns:
        x = features[col].values
        bk, bt = best_threshold_kappa(x, y, THRESHOLD_QUANTILES)
        auc = auc_binary(x, y)
        rows.append({"feature": col, "best_kappa": bk,
                     "best_threshold_value": bt, "auc": auc})
    df = pd.DataFrame(rows).sort_values("auc", ascending=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    df["minority_class_frac"] = float(min(np.mean(y == 0), np.mean(y == 1)))
    return df


# ---------- datasets to compare ----------
codes = [
    "2025-09-25-07",   # original (sin_worm_angle winner)
    "2025-09-18-01",   # replication candidate (sin_worm_angle winner)
    "2025-09-18-17",   # contrast (body_rms winner, AUC 0.95)
]
FORCE_RECOMPUTE = True   # ensure all three use _output preprocessing
print(f"comparing {len(codes)} datasets: {codes}")

# ---------- run Phase A on each ----------
def find_h5(code: str) -> Path | None:
    """Look in _output, then _output_original."""
    for suffix in ("_output", "_output_original"):
        h5 = DATA_ROOT / f"{code}{suffix}" / f"{code}-data.h5"
        if h5.exists():
            return h5
    return None


per_dataset = {}
class_balance = {}
for code in codes:
    h5 = find_h5(code)
    if h5 is None:
        print(f"  [{code}] missing H5; skipped")
        continue
    print(f"  [{code}] H5 = {h5.parent.name}")
    print(f"  [{code}] running...")
    try:
        df = run_phase_A(code, h5)
        if df is None:
            continue
        per_dataset[code] = df.set_index("feature")["auc"]
        # also record class balance
        ds = au.load_dataset(h5)
        ns, _ = au.fit_neural_hmm(ds.traces, n_states=2, n_pcs=N_PCS,
                                  random_state=RNG_SEED)
        class_balance[code] = float(min(np.mean(ns == 0), np.mean(ns == 1)))
    except Exception as e:
        print(f"    failed: {e}")

print(f"\n{len(per_dataset)} datasets analyzed successfully")

# ---------- assemble wide table (feature x dataset) -> AUC ----------
auc_wide = pd.DataFrame(per_dataset)   # rows = features, cols = datasets
auc_wide.to_csv(OUT_ROOT / "cross_dataset_auc_wide.csv")

# Per-feature stats
stats = pd.DataFrame({
    "n_animals": auc_wide.count(axis=1),
    "median_auc": auc_wide.median(axis=1),
    "mean_auc": auc_wide.mean(axis=1),
    "min_auc": auc_wide.min(axis=1),
    "max_auc": auc_wide.max(axis=1),
    "std_auc": auc_wide.std(axis=1),
    "n_above_0.7": (auc_wide > 0.7).sum(axis=1),
    "n_above_0.8": (auc_wide > 0.8).sum(axis=1),
})
stats["min_minus_0.5"] = stats["min_auc"] - 0.5   # how much above chance is the worst case
stats.to_csv(OUT_ROOT / "cross_dataset_feature_stats.csv")

print("\n=== TOP-15 most CONSISTENT features (sorted by median AUC, "
      "with min AUC reported) ===")
top_consistent = stats.sort_values("median_auc", ascending=False).head(15)
print(top_consistent[["n_animals", "median_auc", "mean_auc",
                       "min_auc", "max_auc", "n_above_0.7"]]
      .to_string())

print("\n=== TOP-15 by HIGHEST FLOOR (sorted by min AUC) ===")
top_floor = stats.sort_values("min_auc", ascending=False).head(15)
print(top_floor[["n_animals", "min_auc", "median_auc", "max_auc",
                  "n_above_0.7"]].to_string())

# ---------- visualization: feature × dataset AUC heatmap for top consistent ----------
focus = top_consistent.index[:25]
heatmap_df = auc_wide.loc[focus]
heatmap_df = heatmap_df[sorted(heatmap_df.columns)]

fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(heatmap_df.columns)),
                                 0.4 * len(focus) + 1.5))
sns.heatmap(
    heatmap_df, vmin=0.5, vmax=1.0, cmap="viridis",
    annot=True, fmt=".2f", annot_kws={"size": 6},
    cbar_kws={"label": "univariate AUC vs neural HMM"},
    ax=ax,
)
ax.set_xlabel("dataset")
ax.set_ylabel("feature (top-25 by median AUC)")
ax.set_title(f"Cross-dataset univariate AUC (n={len(heatmap_df.columns)} animals)")
fig.tight_layout()
fig.savefig(OUT_ROOT / "cross_dataset_top_consistent_heatmap.png",
            bbox_inches="tight", dpi=150)
print(f"\nsaved {OUT_ROOT/'cross_dataset_top_consistent_heatmap.png'}")
plt.close(fig)

# ---------- visualization: distribution of AUC per top feature ----------
focus2 = top_consistent.index[:15]
fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(focus2))))
plot_df = (auc_wide.loc[focus2].reset_index()
           .melt(id_vars="feature", var_name="dataset", value_name="auc"))
sns.stripplot(data=plot_df, y="feature", x="auc", color="C0",
              size=5, alpha=0.6, ax=ax)
# overlay median bar
for i, f in enumerate(focus2):
    med = stats.loc[f, "median_auc"]
    mn = stats.loc[f, "min_auc"]
    ax.plot([mn, stats.loc[f, "max_auc"]], [i, i],
            color="gray", lw=1.0, alpha=0.5)
    ax.plot([med], [i], "o", color="C3", markersize=8, alpha=0.8)
ax.axvline(0.5, color="k", lw=0.5, ls="--", alpha=0.6)
ax.axvline(0.7, color="C2", lw=0.5, ls="--", alpha=0.6, label="0.7")
ax.set_xlim(0.45, 1.0)
ax.set_xlabel("univariate AUC vs neural HMM")
ax.set_title(f"Top-15 most consistent features across {len(heatmap_df.columns)} animals\n"
             f"(red = median, line = min-max, dots = per-animal)")
fig.tight_layout()
fig.savefig(OUT_ROOT / "cross_dataset_top_consistent_strip.png",
            bbox_inches="tight", dpi=150)
print(f"saved {OUT_ROOT/'cross_dataset_top_consistent_strip.png'}")
plt.close(fig)

# Also: where does each animal's TOP-1 land? Are they all in the universal set?
print("\n=== Top-1 feature per dataset ===")
top1_per_dataset = auc_wide.idxmax(axis=0)
for code, feat in top1_per_dataset.items():
    rank_in_consistent = (
        list(stats.sort_values("median_auc", ascending=False).index).index(feat) + 1
        if feat in stats.index else None
    )
    print(f"  {code:20s}  top-1: {feat:40s}  "
          f"(AUC={auc_wide.loc[feat, code]:.3f}, "
          f"consistency rank={rank_in_consistent})")
