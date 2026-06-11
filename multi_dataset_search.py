"""
Run the Phase A univariate threshold sweep across N randomly-sampled datasets
and compare the top features per animal. Focus question: does sin(worm_angle)
remain the top predictor across animals, or was it specific to 2025-09-25-07?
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
N_SAMPLES = 5
RNG_SEED = 0
EXCLUDE_CODES = {"2025-09-25-07"}     # already analyzed
TARGET = "neural_hmm"
N_PCS = 10
K = 3
THRESHOLD_QUANTILES = np.arange(5, 100, 5)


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
                bk = k
                bt = float(q)
    return float(bk), bt


def auc_binary(x, y):
    mask = ~np.isnan(x)
    if mask.sum() < 50 or len(np.unique(y[mask])) < 2:
        return np.nan
    a = roc_auc_score(y[mask], x[mask])
    return float(max(a, 1 - a))


# pick datasets
all_dirs = sorted(p for p in DATA_ROOT.glob("*_output")
                  if "_output_bad" not in p.name
                  and p.name.replace("_output", "") not in EXCLUDE_CODES)
codes = [p.name.replace("_output", "") for p in all_dirs]
print(f"available _output datasets: {len(codes)}")

rng = np.random.default_rng(RNG_SEED)
sampled_idx = rng.choice(len(codes), size=min(N_SAMPLES, len(codes)),
                         replace=False)
sampled_codes = sorted([codes[i] for i in sampled_idx])
print(f"sampled (seed={RNG_SEED}): {sampled_codes}")


def analyze_one(code: str) -> dict:
    """Run Phase A on one dataset; return summary dict."""
    h5 = DATA_ROOT / f"{code}_output" / f"{code}-data.h5"
    if not h5.exists():
        print(f"  [{code}] MISSING: {h5}")
        return None
    print(f"\n=== {code} ===")
    ds = au.load_dataset(h5)
    print(f"  T={ds.T}, N={ds.N}, dt={ds.dt:.3f}s, "
          f"duration={ds.duration_s:.1f}s")

    neural_states, _ = au.fit_neural_hmm(
        ds.traces, n_states=2, n_pcs=N_PCS, random_state=RNG_SEED
    )
    y = neural_states.astype(int)
    balance = [float(np.mean(y == c)) for c in sorted(set(y))]
    print(f"  neural-HMM class balance: {balance}")

    features, _ = fl.build_feature_library(ds, h5, random_state=RNG_SEED)
    print(f"  features: {features.shape[1]}")

    rows = []
    for col in features.columns:
        x = features[col].values
        bk, bt = best_threshold_kappa(x, y, THRESHOLD_QUANTILES)
        auc = auc_binary(x, y)
        rows.append({
            "feature": col, "best_kappa": bk,
            "best_threshold_value": bt, "auc": auc,
        })
    df = pd.DataFrame(rows).sort_values("auc", ascending=False)
    out_dir = OUT_ROOT / code / "behavior_search"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "A3_univariate_full_ranking.csv", index=False)

    # spotlight: where do sin(worm_angle) variants land?
    sin_rows = df[df["feature"].str.startswith("sin_worm_angle")].copy()
    sin_rows["auc_rank"] = (
        df["auc"].rank(ascending=False, method="min").loc[sin_rows.index]
        .astype(int)
    )
    top1 = df.iloc[0]
    return {
        "code": code,
        "T": ds.T, "N": ds.N, "dt": ds.dt,
        "class_balance_minority": min(balance),
        "top1_feature": top1["feature"],
        "top1_kappa": top1["best_kappa"],
        "top1_auc": top1["auc"],
        "sin_worm_best_feature": sin_rows.iloc[0]["feature"]
            if len(sin_rows) else None,
        "sin_worm_best_kappa": sin_rows.iloc[0]["best_kappa"]
            if len(sin_rows) else np.nan,
        "sin_worm_best_auc": sin_rows.iloc[0]["auc"]
            if len(sin_rows) else np.nan,
        "sin_worm_best_rank": int(sin_rows.iloc[0]["auc_rank"])
            if len(sin_rows) else None,
    }


results = []
for c in sampled_codes:
    r = analyze_one(c)
    if r is not None:
        results.append(r)

summary = pd.DataFrame(results)
print("\n=== Cross-dataset summary ===")
print(summary.to_string(index=False))
summary.to_csv(OUT_ROOT / "multi_dataset_summary.csv", index=False)

# figure: per-dataset top-1 AUC and sin(worm_angle) AUC
fig, ax = plt.subplots(figsize=(8, 4))
ind = np.arange(len(summary))
width = 0.4
ax.bar(ind - width / 2, summary["top1_auc"], width,
       label="top-1 feature (any)", color="C0")
ax.bar(ind + width / 2, summary["sin_worm_best_auc"], width,
       label="best sin(worm_angle) variant", color="C3")
ax.set_xticks(ind)
ax.set_xticklabels(summary["code"], rotation=20, ha="right", fontsize=8)
ax.set_ylabel("univariate AUC vs neural HMM")
ax.set_title(f"Cross-dataset generalization (n={len(summary)} animals, seed={RNG_SEED})")
ax.axhline(0.5, color="gray", lw=0.5, ls="--")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
for i, row in summary.iterrows():
    ax.text(i + width / 2, row["sin_worm_best_auc"] + 0.005,
            f"rank {row['sin_worm_best_rank']}",
            ha="center", va="bottom", fontsize=7)
fig.tight_layout()
out_fig = OUT_ROOT / "multi_dataset_sin_worm_angle.png"
fig.savefig(out_fig, bbox_inches="tight", dpi=150)
print(f"\nsaved {out_fig}")
plt.close(fig)
