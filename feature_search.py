"""
Behavioral feature search for predicting neural state.

Treats the neural classification (2-state PCA-Gaussian-HMM by default) as
ground truth, and searches the behavioral feature space for combinations
that predict it. Run end-to-end, or step through `# %%` cells in VS Code.
"""

# %% Cell 1 — imports + config
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
    roc_auc_score, roc_curve,
)
from sklearn.preprocessing import StandardScaler

import alignment_utils as au
import feature_library as fl

DATASET_CODE = "2025-09-25-07"
DATA_ROOT = Path(
    "/store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed"
)
H5_PATH = DATA_ROOT / f"{DATASET_CODE}_output_original" / f"{DATASET_CODE}-data.h5"

OUT_DIR = Path(__file__).resolve().parent / DATASET_CODE / "behavior_search"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "neural_hmm"          # "neural_hmm" or "dominant_ensemble"
N_PCS = 10
N_BLOCKS = 5
RNG_SEED = 0
K = 3
THRESHOLD_QUANTILES = np.arange(5, 100, 5)
LAG_SCAN_S = np.arange(-30, 31, 1)

sns.set_context("paper")
plt.rcParams["figure.dpi"] = 110


def save(fig, name):
    p = OUT_DIR / name
    fig.savefig(p, bbox_inches="tight", dpi=150)
    print(f"  saved {p}")
    return p


# %% Cell 2 — load data, compute neural target
ds = au.load_dataset(H5_PATH)
T, N, dt = ds.T, ds.N, ds.dt
print(f"T={T}, N={N}, dt={dt:.4f}s, duration={ds.duration_s:.1f}s")
t_min = ds.t / 60.0

if TARGET == "neural_hmm":
    neural_states, _ = au.fit_neural_hmm(
        ds.traces, n_states=2, n_pcs=N_PCS, random_state=RNG_SEED
    )
    y_full = neural_states.astype(int)
    n_classes = 2
elif TARGET == "dominant_ensemble":
    labels = au.cluster_neurons(ds.traces, K=K, random_state=RNG_SEED)
    cmeans = au.cluster_mean_traces(ds.traces, labels)
    y_full = np.argmax(cmeans, axis=1).astype(int)
    n_classes = K
else:
    raise ValueError(f"unknown TARGET: {TARGET}")

print(f"target = {TARGET}, classes = {sorted(set(y_full))}, "
      f"class balance = {[float(np.mean(y_full == c)) for c in sorted(set(y_full))]}")


# %% Cell 3 — build feature library
features, summary = fl.build_feature_library(ds, H5_PATH, random_state=RNG_SEED)
print(f"feature count: {features.shape[1]}")
summary.to_csv(OUT_DIR / "00_feature_library_summary.csv", index=False)
print(f"  saved {OUT_DIR/'00_feature_library_summary.csv'}")


# %% Cell 4 — Phase A: univariate threshold sweep
def best_threshold_kappa(x, y, quantiles_pct):
    """Return (best_kappa, best_thresh_value, best_quantile_pct)
    over a threshold sweep, taking the best of the two label assignments."""
    mask = ~np.isnan(x)
    if mask.sum() < 50:
        return np.nan, np.nan, np.nan
    x_v, y_v = x[mask], y[mask]
    qs = np.percentile(x_v, quantiles_pct)
    best_k = -1.0
    best_t = np.nan
    best_q = np.nan
    for q_pct, q in zip(quantiles_pct, qs):
        above = (x_v > q).astype(int)
        if len(np.unique(above)) < 2:
            continue
        for flip in (False, True):
            pred = 1 - above if flip else above
            # for multiclass targets, kappa still works with single-label pred
            k = cohen_kappa_score(pred, y_v)
            if k > best_k:
                best_k = k
                best_t = float(q)
                best_q = float(q_pct)
    return float(best_k), best_t, best_q


def auc_threshfree(x, y):
    """For binary y: AUC using x as score, max over sign."""
    mask = ~np.isnan(x)
    if mask.sum() < 50 or len(np.unique(y[mask])) < 2:
        return np.nan
    y_v = y[mask]
    x_v = x[mask]
    if n_classes == 2:
        try:
            a = roc_auc_score(y_v, x_v)
            return float(max(a, 1 - a))
        except ValueError:
            return np.nan
    # multiclass: one-vs-rest macro AUC
    try:
        return float(roc_auc_score(y_v, x_v, multi_class="ovr",
                                   labels=list(range(n_classes))))
    except (ValueError, TypeError):
        return np.nan


def balanced_acc_at(x, y, thresh):
    """Balanced accuracy at the given threshold (best of both orientations)."""
    mask = ~np.isnan(x)
    x_v, y_v = x[mask], y[mask]
    above = (x_v > thresh).astype(int)
    if len(np.unique(above)) < 2:
        return np.nan
    return float(max(
        balanced_accuracy_score(y_v, above),
        balanced_accuracy_score(y_v, 1 - above),
    ))


rows = []
for col in features.columns:
    x = features[col].values
    bk, bt, bq = best_threshold_kappa(x, y_full, THRESHOLD_QUANTILES)
    auc = auc_threshfree(x, y_full) if n_classes == 2 else np.nan
    ba = balanced_acc_at(x, y_full, bt) if not np.isnan(bt) else np.nan
    rows.append({
        "feature": col,
        "best_kappa": bk,
        "best_threshold_value": bt,
        "best_threshold_quantile_pct": bq,
        "auc": auc,
        "balanced_accuracy_at_best_thresh": ba,
    })

phaseA = pd.DataFrame(rows).sort_values("best_kappa", ascending=False)
phaseA.to_csv(OUT_DIR / "A3_univariate_full_ranking.csv", index=False)
print("\n--- Phase A: top 15 by kappa ---")
print(phaseA.head(15).to_string(index=False))


# Phase A bar charts
def _barplot(df_top, value_col, title, fname):
    fig, ax = plt.subplots(figsize=(8, max(4, len(df_top) * 0.22)))
    df_plot = df_top.iloc[::-1]
    ax.barh(df_plot["feature"], df_plot[value_col], color="C0")
    ax.set_xlabel(value_col)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    save(fig, fname)
    plt.close(fig)


_barplot(phaseA.head(30), "best_kappa",
         f"Phase A: top-30 univariate features by kappa (target={TARGET})",
         "A1_univariate_kappa_top30.png")
if n_classes == 2:
    _barplot(phaseA.sort_values("auc", ascending=False).head(30), "auc",
             f"Phase A: top-30 by AUC (target={TARGET})",
             "A2_univariate_auc_top30.png")


# %% Cell 5 — Phase B: multivariate models (time-blocked CV)
def time_block_splits(T, n_blocks):
    block = T // n_blocks
    for b in range(n_blocks):
        s = b * block
        e = (b + 1) * block if b < n_blocks - 1 else T
        test = np.arange(s, e)
        train = np.concatenate([np.arange(0, s), np.arange(e, T)])
        yield train, test


# pick top-30 by AUC for binary, by kappa for multiclass
rank_col = "auc" if n_classes == 2 else "best_kappa"
top30 = phaseA.sort_values(rank_col, ascending=False).head(30)["feature"].tolist()
X_full = features[top30].values
y_target = y_full

# drop rows with any NaN among the selected features
nan_mask = np.isnan(X_full).any(axis=1)
X = X_full[~nan_mask]
y = y_target[~nan_mask]
keep_idx = np.where(~nan_mask)[0]
print(f"\nPhase B: using {X.shape[0]} of {len(y_target)} frames "
      f"({nan_mask.sum()} dropped for NaN), {X.shape[1]} features")


def cv_score(model_fn, X, y, n_blocks):
    """Returns (cv_kappa, cv_auc, fold_preds, fold_indices, fitted_full)."""
    kappas, aucs = [], []
    preds_full = np.full(len(y), np.nan)
    proba_full = np.full(len(y), np.nan)
    for tr, te in time_block_splits(len(y), n_blocks):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        model = model_fn()
        model.fit(Xtr, y[tr])
        p = model.predict(Xte)
        preds_full[te] = p
        if hasattr(model, "predict_proba") and len(model.classes_) == 2:
            proba_full[te] = model.predict_proba(Xte)[:, 1]
        kappas.append(cohen_kappa_score(y[te], p))
        if n_classes == 2 and len(np.unique(y[te])) == 2:
            try:
                if hasattr(model, "predict_proba"):
                    aucs.append(roc_auc_score(
                        y[te], model.predict_proba(Xte)[:, 1]))
                else:
                    aucs.append(roc_auc_score(y[te], p))
            except ValueError:
                pass
    # fit on full data for inspection
    scaler_full = StandardScaler()
    Xs = scaler_full.fit_transform(X)
    model_full = model_fn()
    model_full.fit(Xs, y)
    return {
        "cv_kappa_mean": float(np.mean(kappas)),
        "cv_kappa_std": float(np.std(kappas)),
        "cv_auc_mean": float(np.mean(aucs)) if aucs else np.nan,
        "preds_full": preds_full,
        "proba_full": proba_full,
        "model_full": model_full,
        "scaler_full": scaler_full,
    }


def build_l2():
    return LogisticRegression(
        penalty="l2", C=1.0, class_weight="balanced",
        solver="lbfgs", max_iter=1000, random_state=RNG_SEED,
    )


def build_l1():
    return LogisticRegression(
        penalty="l1", C=0.5, class_weight="balanced",
        solver="liblinear", max_iter=2000, random_state=RNG_SEED,
    )


def build_rf():
    return RandomForestClassifier(
        n_estimators=200, max_depth=None,
        class_weight="balanced", random_state=RNG_SEED, n_jobs=-1,
    )


# liblinear with L1 doesn't natively support multiclass without OvR; the
# default 'auto' handles this. Multinomial L1 needs saga.
def build_l1_multi():
    return LogisticRegression(
        penalty="l1", C=0.5, class_weight="balanced",
        solver="saga", max_iter=4000, random_state=RNG_SEED,
    )


model_builders = {
    "L2-logistic": build_l2,
    "L1-logistic": build_l1_multi if n_classes > 2 else build_l1,
    "RF": build_rf,
}

results = {}
for name, builder in model_builders.items():
    print(f"  fitting {name}...")
    results[name] = cv_score(builder, X, y, N_BLOCKS)
    print(f"    CV kappa = {results[name]['cv_kappa_mean']:.3f} "
          f"± {results[name]['cv_kappa_std']:.3f}, "
          f"CV AUC = {results[name]['cv_auc_mean']}")

# B1: model comparison
fig, ax = plt.subplots(figsize=(6, 3.5))
names = list(results.keys())
means = [results[n]["cv_kappa_mean"] for n in names]
stds = [results[n]["cv_kappa_std"] for n in names]
ax.bar(names, means, yerr=stds, capsize=4, color=["C0", "C1", "C2"])
ax.set_ylabel("CV kappa (5-block time-CV)")
ax.set_title(f"Phase B: multivariate model comparison (target={TARGET})")
ax.axhline(0, color="k", lw=0.5)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "B1_multivariate_model_comparison.png")
plt.close(fig)


# B2: feature importances per model
def get_importances(model, name, feat_names):
    if name == "RF":
        return pd.Series(model.feature_importances_, index=feat_names)
    coefs = model.coef_
    if coefs.ndim == 2 and coefs.shape[0] == 1:
        return pd.Series(np.abs(coefs[0]), index=feat_names)
    # multiclass: mean absolute coefficient per feature
    return pd.Series(np.mean(np.abs(coefs), axis=0), index=feat_names)


fig, axes = plt.subplots(1, len(results), figsize=(15, 6), sharey=False)
if len(results) == 1:
    axes = [axes]
for ax, (name, res) in zip(axes, results.items()):
    imp = get_importances(res["model_full"], name, top30)
    imp = imp.sort_values(ascending=True).tail(15)
    ax.barh(imp.index, imp.values, color="C0")
    ax.set_title(name)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="x", alpha=0.3)
fig.suptitle(f"Phase B: top-15 features per model (target={TARGET})")
fig.tight_layout()
save(fig, "B2_top_feature_importances.png")
plt.close(fig)


# %% Cell 6 — Phase C: lag-tuned multivariate
top10 = phaseA.sort_values(rank_col, ascending=False).head(10)["feature"].tolist()
print(f"\nPhase C: lag-tuning top-10 features: {top10}")


def lag_scan_for_feature(name, ds, y, lags_s):
    """For one feature, scan lag in seconds → AUC.
    Recompute the unsmoothed/smoothed feature once, then shift."""
    x_base = features[name].values
    aucs = np.full(len(lags_s), np.nan)
    for i, L_s in enumerate(lags_s):
        x_shift = fl.time_lag(x_base, int(round(L_s / ds.dt)))
        a = auc_threshfree(x_shift, y) if n_classes == 2 else (
            best_threshold_kappa(x_shift, y, THRESHOLD_QUANTILES)[0]
        )
        aucs[i] = a
    return aucs


lag_aucs_per_feat = {}
optimal_lags_s = {}
for name in top10:
    aucs = lag_scan_for_feature(name, ds, y_target, LAG_SCAN_S)
    lag_aucs_per_feat[name] = aucs
    idx = int(np.nanargmax(aucs))
    optimal_lags_s[name] = float(LAG_SCAN_S[idx])

# C1: per-feature AUC vs lag
ncol = 2
nrow = (len(top10) + ncol - 1) // ncol
fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.0 * nrow), sharex=True)
axes = np.array(axes).flatten()
for i, name in enumerate(top10):
    ax = axes[i]
    aucs = lag_aucs_per_feat[name]
    ax.plot(LAG_SCAN_S, aucs, color="C0", lw=1.2)
    L_star = optimal_lags_s[name]
    ax.axvline(0, color="gray", lw=0.5, ls=":")
    ax.axvline(L_star, color="C3", lw=0.8, ls="--",
               label=f"peak @ {L_star:+.0f}s")
    ax.set_title(name, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("lag (s)")
    ax.set_ylabel("score" if n_classes > 2 else "AUC")
    ax.legend(fontsize=7, loc="lower right")
for i in range(len(top10), len(axes)):
    axes[i].axis("off")
fig.suptitle(f"Phase C: per-feature lag scan (target={TARGET}; + = future, - = past)")
fig.tight_layout()
save(fig, "C1_lag_tuned_per_feature.png")
plt.close(fig)


# Lag-shifted multivariate fit
X_lag = np.column_stack([
    fl.time_lag(features[name].values, int(round(optimal_lags_s[name] / dt)))
    for name in top10
])
nan_lag = np.isnan(X_lag).any(axis=1)
X_lag_clean = X_lag[~nan_lag]
y_lag_clean = y_target[~nan_lag]

# zero-lag baseline using the same top10 for fair comparison
X_zero = features[top10].values
nan_zero = np.isnan(X_zero).any(axis=1)
X_zero_clean = X_zero[~nan_zero]
y_zero_clean = y_target[~nan_zero]

print(f"\nLag-tuned: {X_lag_clean.shape[0]} frames after NaN-drop")
print(f"Zero-lag baseline: {X_zero_clean.shape[0]} frames")

res_lag_tuned = cv_score(build_l2, X_lag_clean, y_lag_clean, N_BLOCKS)
res_zero_lag = cv_score(build_l2, X_zero_clean, y_zero_clean, N_BLOCKS)

fig, ax = plt.subplots(figsize=(6, 3.5))
labels_c = ["L2 (zero-lag, top-10)", "L2 (lag-tuned, top-10)"]
vals = [res_zero_lag["cv_kappa_mean"], res_lag_tuned["cv_kappa_mean"]]
errs = [res_zero_lag["cv_kappa_std"], res_lag_tuned["cv_kappa_std"]]
ax.bar(labels_c, vals, yerr=errs, capsize=4, color=["C0", "C3"])
for i, v in enumerate(vals):
    ax.text(i, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_ylabel("CV kappa")
ax.set_title(f"Phase C: zero-lag vs lag-tuned (target={TARGET})")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "C2_lag_tuned_vs_zerolag.png")
plt.close(fig)

# table of optimal lags
print("\nOptimal lags (per feature):")
for name, L in optimal_lags_s.items():
    print(f"  {name:50s} lag = {L:+.0f} s")


# %% Cell 7 — Phase D: visualization of best model
# choose the model with highest CV kappa
all_results = {**results, "L2-lag-tuned": res_lag_tuned}
best_name = max(all_results.keys(),
                key=lambda n: all_results[n]["cv_kappa_mean"])
best = all_results[best_name]
print(f"\nPhase D: best model = {best_name}, "
      f"CV kappa = {best['cv_kappa_mean']:.3f}")

# concatenated out-of-fold predictions vs actual
# build full-length predicted series (NaN where dropped)
predicted_full = np.full(T, np.nan)
if best_name == "L2-lag-tuned":
    valid_idx = np.where(~nan_lag)[0]
else:
    valid_idx = keep_idx
predicted_full[valid_idx] = best["preds_full"]

# D1: predicted vs actual state bars + top-3 features + behavior traces
top3 = phaseA.sort_values(rank_col, ascending=False).head(3)["feature"].tolist()

fig = plt.figure(figsize=(11, 7))
gs = fig.add_gridspec(
    nrows=8, ncols=1,
    height_ratios=[0.25, 0.25, 0.07, 0.6, 0.6, 0.6, 0.6, 0.6],
    hspace=0.18,
)
ax_pred = fig.add_subplot(gs[0])
ax_act = fig.add_subplot(gs[1], sharex=ax_pred)
ax_gap = fig.add_subplot(gs[2], sharex=ax_pred); ax_gap.axis("off")
ax_v = fig.add_subplot(gs[3], sharex=ax_pred)
ax_w = fig.add_subplot(gs[4], sharex=ax_pred)
ax_f = [fig.add_subplot(gs[5 + i], sharex=ax_pred) for i in range(3)]

CLASS_COLORS = ["#4daf4a", "#984ea3", "#ff7f0e"]
for i in range(T - 1):
    if not np.isnan(predicted_full[i]):
        ax_pred.axvspan(t_min[i], t_min[i + 1],
                        color=CLASS_COLORS[int(predicted_full[i])])
    ax_act.axvspan(t_min[i], t_min[i + 1],
                   color=CLASS_COLORS[int(y_full[i])])
ax_pred.set_yticks([]); ax_pred.set_ylabel("predicted", rotation=0, ha="right", va="center")
ax_act.set_yticks([]); ax_act.set_ylabel("actual", rotation=0, ha="right", va="center")

ax_v.plot(t_min, ds.velocity, color="black", lw=0.7)
ax_v.set_ylabel("velocity\n(mm/s)", fontsize=8)
ax_w.plot(t_min, np.degrees(ds.ang_vel), color="black", lw=0.7)
ax_w.axhline(0, color="gray", lw=0.4, ls=":")
ax_w.set_ylabel("ang vel\n(deg/s)", fontsize=8)

for ax, fname in zip(ax_f, top3):
    x = features[fname].values
    ax.plot(t_min, x, color="C3", lw=0.7)
    ax.set_ylabel(fname[:24], fontsize=7)
    ax.tick_params(labelsize=7)

ax_f[-1].set_xlabel("time (min)")
fig.suptitle(f"Phase D: best model ({best_name}) predicted vs actual {TARGET} "
             f"+ top-3 features (CV kappa = {best['cv_kappa_mean']:.3f})")
save(fig, "D1_best_model_predicted_vs_actual.png")
plt.close(fig)

# D2: confusion matrix
valid_pred_mask = ~np.isnan(predicted_full)
cm = confusion_matrix(
    y_full[valid_pred_mask],
    predicted_full[valid_pred_mask].astype(int),
    labels=list(range(n_classes)),
)
fig, ax = plt.subplots(figsize=(4, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
ax.set_xlabel("predicted"); ax.set_ylabel("actual")
ax.set_title(f"Confusion matrix — {best_name}\n"
             f"(CV kappa = {best['cv_kappa_mean']:.3f})")
fig.tight_layout()
save(fig, "D2_confusion_matrix.png")
plt.close(fig)

# D3: top-3 features over time with neural state shading (use class color from y_full)
fig, axes = plt.subplots(3, 1, figsize=(11, 4.5), sharex=True)
for ax, fname in zip(axes, top3):
    for i in range(T - 1):
        ax.axvspan(t_min[i], t_min[i + 1],
                   color=CLASS_COLORS[int(y_full[i])], alpha=0.15)
    ax.plot(t_min, features[fname].values, color="black", lw=0.7)
    ax.set_ylabel(fname[:30], fontsize=8)
axes[-1].set_xlabel("time (min)")
fig.suptitle(f"Top-3 features over time, shaded by {TARGET}")
save(fig, "D3_top3_features_over_time.png")
plt.close(fig)

# D4: ROC curves for top-3 univariate predictors (binary only)
if n_classes == 2:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for fname in top3:
        x = features[fname].values
        m = ~np.isnan(x)
        # pick the orientation with AUC > 0.5
        a = roc_auc_score(y_full[m], x[m])
        score = x[m] if a >= 0.5 else -x[m]
        fpr, tpr, _ = roc_curve(y_full[m], score)
        ax.plot(fpr, tpr, lw=1.5,
                label=f"{fname[:25]} (AUC = {max(a, 1-a):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.5)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(f"ROC — top-3 univariate predictors (target={TARGET})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "D4_roc_top3.png")
    plt.close(fig)

# D5: disagreement intervals
disagree = (predicted_full != y_full) & valid_pred_mask
fig, ax = plt.subplots(figsize=(11, 1.6))
for i in range(T - 1):
    if disagree[i]:
        ax.axvspan(t_min[i], t_min[i + 1], color="red", alpha=0.4)
    elif valid_pred_mask[i]:
        ax.axvspan(t_min[i], t_min[i + 1], color="green", alpha=0.2)
ax.set_yticks([])
ax.set_xlim(t_min[0], t_min[-1])
ax.set_xlabel("time (min)")
ax.set_title(f"Disagreement intervals ({best_name}, {TARGET}) "
             f"— red = wrong, green = correct, white = NaN")
fig.tight_layout()
save(fig, "D5_disagreement_intervals.png")
plt.close(fig)


# %% Cell 8 — Phase E: iteration helper (function definition)
def eval_one_feature(name, threshold=None):
    """Quick one-feature evaluation."""
    if name not in features.columns:
        raise KeyError(f"{name} not in feature library")
    x = features[name].values
    m = ~np.isnan(x)
    if threshold is None:
        bk, bt, bq = best_threshold_kappa(x, y_full, THRESHOLD_QUANTILES)
    else:
        bt = threshold
        above = (x[m] > bt).astype(int)
        bk = float(max(
            cohen_kappa_score(above, y_full[m]),
            cohen_kappa_score(1 - above, y_full[m]),
        ))
        bq = float(np.mean(x[m] <= bt) * 100)
    auc = auc_threshfree(x, y_full) if n_classes == 2 else np.nan
    print(f"feature: {name}")
    print(f"  best kappa = {bk:.3f} at threshold = {bt:.4g} "
          f"(quantile = {bq:.1f}%)")
    print(f"  AUC = {auc:.3f}" if not np.isnan(auc) else "")
    fig, ax = plt.subplots(2, 1, figsize=(10, 3.5),
                          gridspec_kw={"height_ratios": [1, 0.2]},
                          sharex=True)
    ax[0].plot(t_min, x, color="black", lw=0.8)
    ax[0].axhline(bt, color="C3", lw=0.8, ls="--", label=f"threshold = {bt:.3g}")
    ax[0].set_ylabel(name[:30])
    ax[0].legend(fontsize=7)
    for i in range(T - 1):
        ax[1].axvspan(t_min[i], t_min[i + 1],
                      color=CLASS_COLORS[int(y_full[i])], alpha=0.7)
    ax[1].set_yticks([])
    ax[1].set_xlabel("time (min)")
    ax[1].set_ylabel("target", rotation=0, ha="right", va="center")
    fig.suptitle(f"eval_one_feature: {name}")
    fig.tight_layout()
    plt.show()
    return {"feature": name, "best_kappa": bk, "best_threshold": bt,
            "best_quantile_pct": bq, "auc": auc}


# %% Cell 9 — Summary CSV and verification
summary_rows = [
    {"model": n, "cv_kappa_mean": r["cv_kappa_mean"],
     "cv_kappa_std": r["cv_kappa_std"], "cv_auc_mean": r["cv_auc_mean"]}
    for n, r in all_results.items()
]
summary_df = pd.DataFrame(summary_rows).sort_values(
    "cv_kappa_mean", ascending=False
)
summary_df.to_csv(OUT_DIR / "summary.csv", index=False)
print("\n=== Phase B/C summary ===")
print(summary_df.to_string(index=False))

# Optimal lags table
pd.DataFrame(
    {"feature": list(optimal_lags_s.keys()),
     "optimal_lag_s": list(optimal_lags_s.values())}
).to_csv(OUT_DIR / "C_optimal_lags.csv", index=False)


print("\n=== Verification ===")
# (1) feature counts and NaN counts
print(f"  (1) features = {features.shape[1]}, "
      f"frames with any NaN = {features.isna().any(axis=1).sum()}/{T}")

# (3) feed the neural target itself as a 'feature'
y_as_feat = y_full.astype(float)
bk_self, bt_self, _ = best_threshold_kappa(y_as_feat, y_full, THRESHOLD_QUANTILES)
print(f"  (3) target-as-feature: kappa = {bk_self:.3f} (target 1.0)")

# (4) null check via circular shift
rng = np.random.default_rng(RNG_SEED)
shift = rng.integers(50, T - 50)
y_shift = np.roll(y_full, shift)
bk_null, _, _ = best_threshold_kappa(y_shift.astype(float), y_full,
                                     THRESHOLD_QUANTILES)
print(f"  (4) circ-shifted target: kappa = {bk_null:.3f} (target ~0)")

# (5) intercept-only CV
X_intercept = np.ones((len(y), 1))

def build_intercept_only():
    return LogisticRegression(C=1e6, class_weight="balanced", max_iter=200)

ko = cv_score(build_intercept_only, X_intercept, y, N_BLOCKS)
print(f"  (5) intercept-only CV kappa = {ko['cv_kappa_mean']:.3f} (target ~0)")

# (7) disagreement fraction
if valid_pred_mask.sum() > 0:
    acc = (predicted_full[valid_pred_mask] == y_full[valid_pred_mask]).mean()
    dis = disagree.sum() / valid_pred_mask.sum()
    print(f"  (7) accuracy + disagreement = {acc:.3f} + {dis:.3f} "
          f"= {acc + dis:.3f} (target 1.0)")

print(f"\nAll outputs in {OUT_DIR}")
