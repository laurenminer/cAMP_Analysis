"""
Task 5: relate AVDR neural activity to behavior.

Target: AVDR's z-scored fluorescence trace, binarized at its own median per
animal. This gives a 50/50 binary target per animal (consistent with our
earlier behavioral feature-search approach).

For each of the ~252 behavioral features (same library used previously),
compute the univariate AUC at lags from -30 s to +30 s. Aggregate across
the 4 animals where AVDR is matched.

Outputs:
  - tables/12_avdr_per_animal_univariate.csv     all (animal, feature, lag, auc)
  - tables/13_avdr_feature_summary.csv           per-feature cross-animal stats
  - figures/21_avdr_top_features.png             bar plot of top predictors
  - figures/22_avdr_lag_scan_top5.png            AUC vs lag for top 5 features
  - figures/23_avdr_trace_with_top_feature.png   AVDR trace + top feature overlay
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Make parent helpers importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import alignment_utils as au   # noqa: E402
import feature_library as fl   # noqa: E402
import neuropal_utils as nu    # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"

TARGET_CLASS = "AVDR"
LAG_SCAN_S = np.arange(-30, 31, 1)


# ---------------------------------------------------------------------------
# 1. Identify AVDR-matched animals
# ---------------------------------------------------------------------------
census = pd.read_csv(TBL_DIR / "02_neuropal_census.csv")
neuropal_codes = census.loc[census.has_neuropal, "dataset_code"].tolist()

ds_for_code = {}        # alignment_utils.Dataset (has velocity etc.)
ds_neuro_for_code = {}  # NeuropalDataset (for AVDR column lookup)
trace_col_for_code = {}
for code in neuropal_codes:
    ds_neuro = nu.load_neuropal_dataset(code)
    matched = nu.matched_named_neurons(ds_neuro)
    row = matched[matched.neuron_class == TARGET_CLASS]
    if len(row) == 0:
        continue
    h5 = nu.find_h5(code)
    ds_for_code[code] = au.load_dataset(h5)
    ds_neuro_for_code[code] = ds_neuro
    trace_col_for_code[code] = int(row.iloc[0]["trace_col"])

codes = sorted(ds_for_code)
print(f"AVDR-matched animals ({len(codes)}): {codes}")
print(f"  trace columns: {[trace_col_for_code[c] for c in codes]}")


# ---------------------------------------------------------------------------
# 2. For each animal: target, features, lag scan
# ---------------------------------------------------------------------------
def auc_signed(scores, y):
    """Returns max(AUC, 1-AUC) since feature sign is arbitrary."""
    mask = ~np.isnan(scores)
    if mask.sum() < 50 or len(np.unique(y[mask])) < 2:
        return np.nan
    try:
        a = roc_auc_score(y[mask], scores[mask])
        return float(max(a, 1 - a))
    except ValueError:
        return np.nan


rows = []
for code in codes:
    ds = ds_for_code[code]
    h5 = nu.find_h5(code)
    col = trace_col_for_code[code]
    avdr = ds.traces[:, col]
    target = (avdr > np.median(avdr)).astype(int)
    print(f"\n[{code}] AVDR col={col}, target balance: "
          f"{[float(np.mean(target == c)) for c in (0, 1)]}")
    feats, _ = fl.build_feature_library(ds, h5, random_state=0)
    dt = ds.dt
    for feat_name in feats.columns:
        x_base = feats[feat_name].values
        for lag_s in LAG_SCAN_S:
            lag_frames = int(round(lag_s / dt))
            x_shift = fl.time_lag(x_base, lag_frames)
            auc = auc_signed(x_shift, target)
            rows.append({
                "dataset_code": code,
                "feature": feat_name,
                "lag_s": int(lag_s),
                "auc": auc,
            })

per_animal = pd.DataFrame(rows)
per_animal.to_csv(TBL_DIR / "12_avdr_per_animal_univariate.csv", index=False)
print(f"\nWrote {len(per_animal)} (animal, feature, lag) rows")


# ---------------------------------------------------------------------------
# 3. Per-(feature, lag) cross-animal stats
# ---------------------------------------------------------------------------
agg = (per_animal.groupby(["feature", "lag_s"])["auc"]
       .agg(["median", "mean", "min", "max", "std", "count"])
       .reset_index()
       .rename(columns={"median": "auc_median", "mean": "auc_mean",
                        "min": "auc_min", "max": "auc_max",
                        "std": "auc_std", "count": "n_animals"}))

# Best lag per feature by median AUC across animals
best_per_feature = agg.loc[agg.groupby("feature")["auc_median"].idxmax()]
best_per_feature = best_per_feature.sort_values("auc_median", ascending=False)
best_per_feature.to_csv(TBL_DIR / "13_avdr_feature_summary.csv", index=False)
print(f"\nTop 15 features by median AUC across {len(codes)} animals:")
print(best_per_feature[["feature", "lag_s", "auc_median", "auc_min",
                         "auc_max", "n_animals"]].head(15).to_string(index=False))


# ---------------------------------------------------------------------------
# 4. Bar plot of top features
# ---------------------------------------------------------------------------
top = best_per_feature.head(30).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, max(5, 0.22 * len(top))))
ys = np.arange(len(top))
ax.barh(ys, top["auc_median"], color="#377eb8",
        edgecolor="black", linewidth=0.3,
        xerr=[top["auc_median"] - top["auc_min"],
              top["auc_max"] - top["auc_median"]],
        error_kw=dict(ecolor="gray", lw=0.8, capsize=2))
labels = [f"{r['feature']}   lag {int(r['lag_s']):+d}s"
          for _, r in top.iterrows()]
ax.set_yticks(ys)
ax.set_yticklabels(labels, fontsize=7)
ax.set_xlabel(f"median univariate AUC across {len(codes)} animals "
              f"(bars = min/max)")
ax.set_xlim(0.45, 1.0)
ax.axvline(0.5, color="k", lw=0.5, ls="--")
ax.set_title(f"Top 30 univariate predictors of {TARGET_CLASS} (binarized at median)")
fig.tight_layout()
out = FIG_DIR / "21_avdr_top_features.png"
fig.savefig(out, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"\nSaved {out}")


# ---------------------------------------------------------------------------
# 5. Lag scan for top 5
# ---------------------------------------------------------------------------
top5_names = best_per_feature.head(5)["feature"].tolist()
fig, axes = plt.subplots(5, 1, figsize=(9, 9), sharex=True)
for ax, fn in zip(axes, top5_names):
    sub = agg[agg.feature == fn].sort_values("lag_s")
    ax.fill_between(sub["lag_s"], sub["auc_min"], sub["auc_max"],
                    color="C0", alpha=0.18)
    ax.plot(sub["lag_s"], sub["auc_median"], color="C0", lw=1.4)
    best_lag = float(sub.loc[sub["auc_median"].idxmax(), "lag_s"])
    best_med = float(sub["auc_median"].max())
    ax.axvline(0, color="gray", lw=0.5, ls=":")
    ax.axvline(best_lag, color="C3", lw=0.8, ls="--",
               label=f"peak @ {int(best_lag):+d}s  AUC={best_med:.2f}")
    ax.axhline(0.5, color="k", lw=0.4, ls=":")
    ax.set_ylabel(fn[:40], fontsize=8)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0.4, 1.0)
axes[-1].set_xlabel("lag (s)   (+ = behavior leads neural)")
fig.suptitle(f"Lag scan: top 5 univariate predictors of {TARGET_CLASS}", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.985])
out = FIG_DIR / "22_avdr_lag_scan_top5.png"
fig.savefig(out, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 6. AVDR trace + top feature overlay, one panel per animal
# ---------------------------------------------------------------------------
best = best_per_feature.iloc[0]
top_name = best["feature"]
best_lag = int(best["lag_s"])
print(f"\nOverlay using top predictor: {top_name}  (lag {best_lag:+d}s)")

fig, axes = plt.subplots(len(codes), 1, figsize=(10, 1.8 * len(codes)),
                          sharex=False)
if len(codes) == 1:
    axes = [axes]
for ax, code in zip(axes, codes):
    ds = ds_for_code[code]
    col = trace_col_for_code[code]
    t_min = ds.t / 60.0
    avdr = ds.traces[:, col]
    feats, _ = fl.build_feature_library(ds, nu.find_h5(code), random_state=0)
    f = feats[top_name].values
    f_shift = fl.time_lag(f, int(round(best_lag / ds.dt)))
    # z-score the feature for visual overlay
    f_z = (f_shift - np.nanmean(f_shift)) / (np.nanstd(f_shift) + 1e-9)
    ax.plot(t_min, avdr, color="C0", lw=0.7, label="AVDR (z-scored)")
    ax.plot(t_min, f_z, color="C3", lw=0.7, alpha=0.7,
            label=f"{top_name[:30]}  (z-scored, lag {best_lag:+d}s)")
    auc_animal = auc_signed(f_shift, (avdr > np.median(avdr)).astype(int))
    ax.set_title(f"{code}  AUC = {auc_animal:.2f}", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(labelsize=7)
    ax.set_xlim(t_min[0], t_min[-1])
axes[-1].set_xlabel("time (min)")
fig.suptitle(f"{TARGET_CLASS} trace vs. top predictor across {len(codes)} animals",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.985])
out = FIG_DIR / "23_avdr_trace_with_top_feature.png"
fig.savefig(out, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"Saved {out}")
