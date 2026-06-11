"""
Round 2 cross-dataset search:

1. Replace the per-animal 2-state neural HMM (which finds different latent
   structure per animal) with a *comparably-defined* neural target:
   sign(PC1 − median(PC1)) of the z-scored trace matrix. By construction
   this gives a balanced 50/50 binary target capturing the highest-variance
   slow neural dimension, defined the same way per animal.

2. Univariate sweep against this new target across the same 3 datasets.

3. Pairwise multivariate logistic regression over the top-N features, with
   5-fold time-blocked CV, ranked by MIN AUC across animals (most stringent
   "what's the worst-case generalization?" criterion).
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import alignment_utils as au
import feature_library as fl

DATA_ROOT = Path(
    "/store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed"
)
OUT_ROOT = Path(__file__).resolve().parent
CODES = ["2025-09-25-07", "2025-09-18-01", "2025-09-11-04", "2025-10-15-02"]
RNG_SEED = 0
THRESHOLD_QUANTILES = np.arange(5, 100, 5)
TOP_N_FOR_PAIRWISE = 30
N_BLOCKS = 5


def find_h5(code: str) -> Path | None:
    for suffix in ("_output", "_output_original"):
        h5 = DATA_ROOT / f"{code}{suffix}" / f"{code}-data.h5"
        if h5.exists():
            return h5
    return None


def pc1_median_target(traces: np.ndarray, random_state: int = 0) -> np.ndarray:
    pc1 = PCA(n_components=1, random_state=random_state).fit_transform(traces)[:, 0]
    return (pc1 > np.median(pc1)).astype(int)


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


def time_block_splits(T, n_blocks):
    block = T // n_blocks
    for b in range(n_blocks):
        s = b * block
        e = (b + 1) * block if b < n_blocks - 1 else T
        test = np.arange(s, e)
        train = np.concatenate([np.arange(0, s), np.arange(e, T)])
        yield train, test


def cv_auc_pair(X_pair: np.ndarray, y: np.ndarray, n_blocks: int) -> float:
    mask = ~np.isnan(X_pair).any(axis=1)
    if mask.sum() < 100 or len(np.unique(y[mask])) < 2:
        return np.nan
    Xc = X_pair[mask]
    yc = y[mask]
    aucs = []
    for tr, te in time_block_splits(len(yc), n_blocks):
        if len(np.unique(yc[tr])) < 2 or len(np.unique(yc[te])) < 2:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xc[tr])
        Xte = sc.transform(Xc[te])
        model = LogisticRegression(
            penalty="l2", C=1.0, class_weight="balanced",
            solver="lbfgs", max_iter=500, random_state=RNG_SEED,
        )
        model.fit(Xtr, yc[tr])
        try:
            aucs.append(roc_auc_score(yc[te], model.predict_proba(Xte)[:, 1]))
        except ValueError:
            continue
    if not aucs:
        return np.nan
    return float(np.mean(aucs))


# ---------- per-dataset: features + new target ----------
per_dataset_features: dict[str, pd.DataFrame] = {}
per_dataset_targets: dict[str, np.ndarray] = {}
per_dataset_dt: dict[str, float] = {}

for code in CODES:
    h5 = find_h5(code)
    if h5 is None:
        print(f"[{code}] missing; skipping")
        continue
    print(f"[{code}] loading…")
    ds = au.load_dataset(h5)
    features, _ = fl.build_feature_library(ds, h5, random_state=RNG_SEED)
    target = pc1_median_target(ds.traces, random_state=RNG_SEED)
    per_dataset_features[code] = features
    per_dataset_targets[code] = target
    per_dataset_dt[code] = ds.dt
    print(f"  T={ds.T}, N={ds.N}, features={features.shape[1]}, "
          f"target class balance={[float(np.mean(target == c)) for c in (0, 1)]}")

datasets = list(per_dataset_features.keys())
print(f"\nProceeding with {len(datasets)} datasets: {datasets}\n")

# ---------- Phase A under new target ----------
print("=== Phase A: univariate threshold sweep against PC1-median target ===")
rankings_per_dataset = {}
for code in datasets:
    features = per_dataset_features[code]
    y = per_dataset_targets[code]
    rows = []
    for col in features.columns:
        x = features[col].values
        bk, bt = best_threshold_kappa(x, y, THRESHOLD_QUANTILES)
        auc = auc_binary(x, y)
        rows.append({"feature": col, "best_kappa": bk,
                     "best_threshold_value": bt, "auc": auc})
    rankings_per_dataset[code] = pd.DataFrame(rows).set_index("feature")
    out_dir = OUT_ROOT / code / "behavior_search"
    out_dir.mkdir(parents=True, exist_ok=True)
    rankings_per_dataset[code].sort_values("auc", ascending=False).to_csv(
        out_dir / "A3_univariate_full_ranking_pc1target.csv"
    )

# wide AUC table
auc_wide = pd.DataFrame({c: rankings_per_dataset[c]["auc"] for c in datasets})
auc_wide.to_csv(OUT_ROOT / "round2_cross_dataset_auc_wide.csv")

stats = pd.DataFrame({
    "n_animals": auc_wide.count(axis=1),
    "median_auc": auc_wide.median(axis=1),
    "min_auc": auc_wide.min(axis=1),
    "max_auc": auc_wide.max(axis=1),
    "std_auc": auc_wide.std(axis=1),
})
stats.to_csv(OUT_ROOT / "round2_feature_stats.csv")

print("\n--- TOP-15 univariate by median AUC (PC1-median target) ---")
print(stats.sort_values("median_auc", ascending=False).head(15).to_string())
print("\n--- TOP-15 univariate by MIN AUC (PC1-median target) ---")
print(stats.sort_values("min_auc", ascending=False).head(15).to_string())

# heatmap of top-25 by median AUC
focus = stats.sort_values("median_auc", ascending=False).head(25).index
hm = auc_wide.loc[focus][sorted(datasets)]
fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(datasets)),
                                 0.4 * len(focus) + 1.5))
sns.heatmap(hm, vmin=0.5, vmax=1.0, cmap="viridis",
            annot=True, fmt=".2f", annot_kws={"size": 6},
            cbar_kws={"label": "univariate AUC (PC1-median target)"},
            ax=ax)
ax.set_xlabel("dataset"); ax.set_ylabel("feature (top-25 by median AUC)")
ax.set_title("Round 2: cross-dataset univariate AUC, PC1-median target")
fig.tight_layout()
fig.savefig(OUT_ROOT / "round2_univariate_heatmap.png",
            bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"saved {OUT_ROOT/'round2_univariate_heatmap.png'}")

# ---------- Pairwise multivariate search ----------
top_features = stats.sort_values("median_auc", ascending=False).head(TOP_N_FOR_PAIRWISE).index.tolist()
print(f"\n=== Pairwise CV-logistic search over top-{TOP_N_FOR_PAIRWISE} features "
      f"({len(top_features) * (len(top_features) - 1) // 2} pairs × {len(datasets)} animals) ===")

pair_rows = []
for f1, f2 in combinations(top_features, 2):
    per_animal_aucs = {}
    for code in datasets:
        features = per_dataset_features[code]
        y = per_dataset_targets[code]
        Xp = features[[f1, f2]].values
        per_animal_aucs[code] = cv_auc_pair(Xp, y, N_BLOCKS)
    a_vals = [v for v in per_animal_aucs.values() if not np.isnan(v)]
    if not a_vals:
        continue
    pair_rows.append({
        "f1": f1, "f2": f2,
        "min_cv_auc": float(np.min(a_vals)),
        "median_cv_auc": float(np.median(a_vals)),
        "mean_cv_auc": float(np.mean(a_vals)),
        **{f"auc_{c}": per_animal_aucs[c] for c in datasets},
    })

pairs = pd.DataFrame(pair_rows).sort_values("min_cv_auc", ascending=False)
pairs.to_csv(OUT_ROOT / "round2_pairwise_ranking.csv", index=False)
print("\n--- TOP-15 pairs by MIN CV AUC across animals ---")
print(pairs.head(15).to_string(index=False))

# Visualize top-15 pairs as a heatmap
focus_pairs = pairs.head(15)
heatmap_df = focus_pairs.set_index(focus_pairs["f1"] + " + " + focus_pairs["f2"])[
    [f"auc_{c}" for c in sorted(datasets)]
]
heatmap_df.columns = [c.replace("auc_", "") for c in heatmap_df.columns]
fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(datasets)),
                                 0.45 * len(heatmap_df) + 1.5))
sns.heatmap(heatmap_df, vmin=0.5, vmax=1.0, cmap="viridis",
            annot=True, fmt=".2f", annot_kws={"size": 7},
            cbar_kws={"label": "CV AUC (5-fold time-blocked)"},
            ax=ax)
ax.set_xlabel("dataset"); ax.set_ylabel("feature pair")
ax.set_title("Round 2: top-15 PAIRS by min CV AUC across animals\n"
             "(target = PC1-median binarization)")
fig.tight_layout()
fig.savefig(OUT_ROOT / "round2_pairwise_heatmap.png",
            bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"saved {OUT_ROOT/'round2_pairwise_heatmap.png'}")

# Per-animal: which pair has the highest CV AUC?
print("\n--- Per-animal: best pair within top-N ---")
for c in datasets:
    col = f"auc_{c}"
    best = pairs.sort_values(col, ascending=False).iloc[0]
    print(f"  {c:15s}  {best['f1']:30s} + {best['f2']:30s}  "
          f"CV AUC = {best[col]:.3f}")
