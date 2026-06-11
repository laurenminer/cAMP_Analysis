"""
Focused look at AVDR vs angular-velocity features only.

Angular-velocity variants in the feature library:
  - ang_vel_deg              (signed)
  - abs_ang_vel_deg          (magnitude)
  - smoothed forms of each at windows 1, 2, 5, 10, 30 s
  - d_ang_vel_deg__smW*       (signed derivative)
  - abs_d_ang_vel_deg__smW*   (magnitude of derivative)
  - turn_rate_in_W            (rolling count of |ang_vel| > 75th percentile)

For each variant, scan lags -30..+30 s, compute AUC against AVDR-binarized-at-
median per animal. Plot:
  - figures/24_avdr_angvel_lag_scan.png   one line per variant, median +
    per-animal spread
  - figures/25_avdr_angvel_best_summary.png  bar chart of best (variant, lag)
  - figures/26_avdr_with_best_angvel_overlay.png  AVDR vs best angvel feature
    per animal, with lag applied

Saves:
  - tables/14_avdr_angvel_lag_scan.csv  full (animal, variant, lag, auc)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import alignment_utils as au   # noqa: E402
import feature_library as fl   # noqa: E402
import neuropal_utils as nu    # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"

TARGET_CLASS = "AVDR"
LAG_SCAN_S = np.arange(-30, 31, 1)


def auc_signed(scores, y):
    mask = ~np.isnan(scores)
    if mask.sum() < 50 or len(np.unique(y[mask])) < 2:
        return np.nan
    try:
        a = roc_auc_score(y[mask], scores[mask])
        return float(max(a, 1 - a))
    except ValueError:
        return np.nan


# --- 1. Animals where AVDR is matched ---
census = pd.read_csv(TBL_DIR / "02_neuropal_census.csv")
codes_all = census.loc[census.has_neuropal, "dataset_code"].tolist()

trials = []
for code in codes_all:
    dn = nu.load_neuropal_dataset(code)
    matched = nu.matched_named_neurons(dn)
    row = matched[matched.neuron_class == TARGET_CLASS]
    if not len(row):
        continue
    h5 = nu.find_h5(code)
    ds = au.load_dataset(h5)
    col = int(row.iloc[0]["trace_col"])
    trials.append((code, ds, col))
codes = [t[0] for t in trials]
print(f"AVDR-matched animals: {codes}")


# --- 2. Identify angular-velocity feature subset ---
sample_feats, _ = fl.build_feature_library(trials[0][1], nu.find_h5(codes[0]),
                                           random_state=0)
angvel_cols = [
    c for c in sample_feats.columns
    if "ang_vel" in c.lower() or "turn_rate" in c.lower()
]
print(f"Angular-velocity variants in library: {len(angvel_cols)}")
for c in angvel_cols:
    print(f"  {c}")


# --- 3. Per-animal lag scan over those features only ---
rows = []
for code, ds, col in trials:
    avdr = ds.traces[:, col]
    y = (avdr > np.median(avdr)).astype(int)
    feats, _ = fl.build_feature_library(ds, nu.find_h5(code), random_state=0)
    dt = ds.dt
    for fn in angvel_cols:
        x_base = feats[fn].values
        for L in LAG_SCAN_S:
            x_shift = fl.time_lag(x_base, int(round(L / dt)))
            rows.append({"dataset_code": code, "feature": fn,
                          "lag_s": int(L),
                          "auc": auc_signed(x_shift, y)})

scan = pd.DataFrame(rows)
scan.to_csv(TBL_DIR / "14_avdr_angvel_lag_scan.csv", index=False)
print(f"\nWrote {len(scan)} rows")


# --- 4. Lag-scan figure (one panel per feature, top 10 by best median AUC) ---
agg = (scan.groupby(["feature", "lag_s"])["auc"]
       .agg(["median", "mean", "min", "max"])
       .reset_index()
       .rename(columns={"median": "auc_median", "mean": "auc_mean",
                        "min": "auc_min", "max": "auc_max"}))
best_per_feat = (agg.loc[agg.groupby("feature")["auc_median"].idxmax()]
                 .sort_values("auc_median", ascending=False))
print("\nTop 15 angular-velocity variants by median best-lag AUC:")
print(best_per_feat[["feature", "lag_s", "auc_median",
                      "auc_min", "auc_max"]].head(15).to_string(index=False))

top_features = best_per_feat.head(10)["feature"].tolist()
fig, axes = plt.subplots(len(top_features), 1, figsize=(9, 1.7 * len(top_features)),
                          sharex=True)
for ax, fn in zip(axes, top_features):
    sub = agg[agg.feature == fn].sort_values("lag_s")
    ax.fill_between(sub["lag_s"], sub["auc_min"], sub["auc_max"],
                     color="C0", alpha=0.18)
    ax.plot(sub["lag_s"], sub["auc_median"], color="C0", lw=1.4,
             label="median across animals")
    # individual animals as light lines
    for code, ds, _ in trials:
        an = scan[(scan.dataset_code == code) & (scan.feature == fn)]
        ax.plot(an["lag_s"], an["auc"], color="gray", lw=0.5, alpha=0.45)
    best_lag = float(sub.loc[sub["auc_median"].idxmax(), "lag_s"])
    best_auc = float(sub["auc_median"].max())
    ax.axvline(0, color="black", lw=0.4, ls=":")
    ax.axvline(best_lag, color="C3", lw=0.7, ls="--",
                label=f"peak @ {int(best_lag):+d}s  AUC={best_auc:.2f}")
    ax.axhline(0.5, color="black", lw=0.3, ls=":")
    ax.set_ylabel(fn, fontsize=8)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_ylim(0.4, 0.85)
axes[-1].set_xlabel("lag (s)   (+ = behavior leads neural; "
                    "− = neural responds to past behavior)")
fig.suptitle(f"AVDR vs angular-velocity variants — lag scan "
             f"(top 10 by median AUC, n={len(codes)} animals)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.985])
out = FIG_DIR / "24_avdr_angvel_lag_scan.png"
fig.savefig(out, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"Saved {out}")


# --- 5. Best (variant, lag) summary bar chart ---
fig, ax = plt.subplots(figsize=(8, max(5, 0.28 * len(best_per_feat))))
top = best_per_feat.iloc[::-1]
ys = np.arange(len(top))
ax.barh(ys, top["auc_median"], color="#377eb8",
         edgecolor="black", linewidth=0.3,
         xerr=[top["auc_median"] - top["auc_min"],
               top["auc_max"] - top["auc_median"]],
         error_kw=dict(ecolor="gray", lw=0.8, capsize=2))
labels = [f"{r['feature']}  lag {int(r['lag_s']):+d}s"
          for _, r in top.iterrows()]
ax.set_yticks(ys)
ax.set_yticklabels(labels, fontsize=7)
ax.axvline(0.5, color="k", lw=0.5, ls="--")
ax.set_xlim(0.45, 0.85)
ax.set_xlabel(f"median AUC across {len(codes)} animals (bars = min/max)")
ax.set_title(f"AVDR — best lag per angular-velocity variant")
fig.tight_layout()
out = FIG_DIR / "25_avdr_angvel_best_summary.png"
fig.savefig(out, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"Saved {out}")


# --- 6. Trace overlay with best angvel feature, per animal ---
best = best_per_feat.iloc[0]
fn = best["feature"]
best_lag = int(best["lag_s"])
print(f"\nOverlay using {fn}  (lag {best_lag:+d}s)")

fig, axes = plt.subplots(len(codes), 1, figsize=(11, 1.9 * len(codes)),
                          sharex=False)
if len(codes) == 1: axes = [axes]
for ax, (code, ds, col) in zip(axes, trials):
    t_min = ds.t / 60.0
    avdr = ds.traces[:, col]
    feats, _ = fl.build_feature_library(ds, nu.find_h5(code), random_state=0)
    f = feats[fn].values
    f_shift = fl.time_lag(f, int(round(best_lag / ds.dt)))
    f_z = (f_shift - np.nanmean(f_shift)) / (np.nanstd(f_shift) + 1e-9)
    ax.plot(t_min, avdr, color="C0", lw=0.8, label="AVDR (z-scored)")
    ax.plot(t_min, f_z, color="C3", lw=0.7, alpha=0.75,
             label=f"{fn[:30]} (z-scored, lag {best_lag:+d}s)")
    auc_an = auc_signed(f_shift, (avdr > np.median(avdr)).astype(int))
    ax.set_title(f"{code}  AUC = {auc_an:.2f}", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(labelsize=7)
    ax.set_xlim(t_min[0], t_min[-1])
axes[-1].set_xlabel("time (min)")
fig.suptitle(f"AVDR vs best angular-velocity predictor across {len(codes)} animals",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.985])
out = FIG_DIR / "26_avdr_with_best_angvel_overlay.png"
fig.savefig(out, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"Saved {out}")
