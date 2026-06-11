"""
Final predictor visualization: the 5-feature RF model that achieved
min CV AUC = 0.833 across the 4 training datasets.

Layout (top to bottom):
  - neural HMM bar (the original 2-state neural HMM)
  - PC1-median-sm4 target bar (the binary target the predictor learned)
  - RF predicted bar (out-of-fold predictions, 5-fold time-block CV)
  - sin(worm_angle) bar at lag +5 s (for visual reference)
  - sorted trace heatmap
"""

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import alignment_utils as au
import feature_library as fl
from combo_search_tier7 import target_pc1_median_smoothed

DATA_ROOT = Path(
    "/store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed"
)
OUT_ROOT = Path(__file__).resolve().parent
RNG_SEED = 0
K = 3
N_BLOCKS = 5
WINNING_FEATURES = [
    "d_ang_vel_deg__smW10s",
    "sin_worm_angle",
    "cos_worm_angle__smW10s",
    "head_angle__smW5s",
    "body_pc1",
]
DATASETS_TO_PLOT = [
    ("2025-09-25-07", "_output_original"),
    ("2025-09-18-01", "_output"),
    ("2025-09-11-04", "_output"),
    ("2025-10-15-02", "_output"),
]


def time_block_indices(T, n_blocks):
    block = T // n_blocks
    for b in range(n_blocks):
        s = b * block
        e = (b + 1) * block if b < n_blocks - 1 else T
        test = np.arange(s, e)
        train = np.concatenate([np.arange(0, s), np.arange(e, T)])
        yield train, test


def oof_predict(X, y, n_blocks):
    out = np.full(len(y), np.nan)
    mask = ~np.isnan(X).any(axis=1)
    idx = np.where(mask)[0]
    Xc = X[mask]; yc = y[mask]
    for tr, te in time_block_indices(len(yc), n_blocks):
        if len(np.unique(yc[tr])) < 2:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xc[tr])
        Xte = sc.transform(Xc[te])
        m = RandomForestClassifier(n_estimators=500, max_depth=5,
                                   class_weight="balanced",
                                   random_state=RNG_SEED, n_jobs=-1)
        m.fit(Xtr, yc[tr])
        out[idx[te]] = m.predict_proba(Xte)[:, 1]
    return out


def plot_one(code, suffix):
    h5 = DATA_ROOT / f"{code}{suffix}" / f"{code}-data.h5"
    if not h5.exists():
        print(f"  {code}: missing"); return
    print(f"\n=== {code} ===")
    ds = au.load_dataset(h5)
    t_min = ds.t / 60.0

    labels = au.cluster_neurons(ds.traces, K=K, random_state=RNG_SEED)
    order = np.argsort(labels)
    neural_states, _ = au.fit_neural_hmm(ds.traces, n_states=2, n_pcs=10,
                                          random_state=RNG_SEED)
    target = target_pc1_median_smoothed(ds.traces, 4)

    features, _ = fl.build_feature_library(ds, h5, random_state=RNG_SEED)
    ftrs_avail = [f for f in WINNING_FEATURES if f in features.columns]
    X = features[ftrs_avail].values
    oof_proba = oof_predict(X, target, N_BLOCKS)
    predicted = (oof_proba > 0.5).astype(float)
    predicted[np.isnan(oof_proba)] = np.nan

    # sin(worm_angle) lag-shifted for reference
    with h5py.File(h5, "r") as f:
        worm_angle = f["behavior/worm_angle"][...].astype(float)
    sin_wa_sm = fl.rolling_mean(np.sin(worm_angle), max(1, int(round(10 / ds.dt))))
    sin_lag = fl.time_lag(sin_wa_sm, int(round(5 / ds.dt)))

    # AUC for this animal
    from sklearn.metrics import roc_auc_score
    mask_v = ~np.isnan(oof_proba)
    try:
        auc = roc_auc_score(target[mask_v], oof_proba[mask_v])
    except ValueError:
        auc = np.nan

    NHMM_COLORS = ["#4daf4a", "#984ea3"]
    BIN_COLORS = ["#cccccc", "#222222"]

    fig = plt.figure(figsize=(11, 6.5))
    gs = fig.add_gridspec(
        nrows=6, ncols=2,
        width_ratios=[1.0, 0.025],
        height_ratios=[0.2, 0.2, 0.2, 0.2, 0.15, 3.0],
        hspace=0.05, wspace=0.04,
    )
    ax_nhmm = fig.add_subplot(gs[0, 0])
    ax_target = fig.add_subplot(gs[1, 0], sharex=ax_nhmm)
    ax_pred = fig.add_subplot(gs[2, 0], sharex=ax_nhmm)
    ax_sin = fig.add_subplot(gs[3, 0], sharex=ax_nhmm)
    ax_tr = fig.add_subplot(gs[5, 0], sharex=ax_nhmm)
    cax_tr = fig.add_subplot(gs[5, 1])
    cax_sin = fig.add_subplot(gs[3, 1])

    for i in range(len(neural_states) - 1):
        ax_nhmm.axvspan(t_min[i], t_min[i + 1],
                        color=NHMM_COLORS[int(neural_states[i])])
        ax_target.axvspan(t_min[i], t_min[i + 1],
                          color=BIN_COLORS[int(target[i])])
        if not np.isnan(predicted[i]):
            ax_pred.axvspan(t_min[i], t_min[i + 1],
                            color=BIN_COLORS[int(predicted[i])])

    ax_nhmm.set_ylabel("neural\nHMM", rotation=0, ha="right", va="center", fontsize=9)
    ax_target.set_ylabel("target\n(PC1med_sm4)", rotation=0, ha="right", va="center", fontsize=9)
    ax_pred.set_ylabel(f"predicted\n(5-feat RF)\nAUC={auc:.2f}",
                       rotation=0, ha="right", va="center", fontsize=9)

    sin_img = ax_sin.imshow(
        sin_lag.reshape(1, -1), aspect="auto", origin="lower",
        extent=[t_min[0], t_min[-1], 0, 1],
        cmap="RdBu_r", vmin=-1, vmax=1,
    )
    ax_sin.set_ylabel("sin(worm_angle)\nsmW10s lag+5s",
                      rotation=0, ha="right", va="center", fontsize=9)
    cb_sin = fig.colorbar(sin_img, cax=cax_sin)
    cb_sin.set_label("sin(θ)", fontsize=8)

    for ax in (ax_nhmm, ax_target, ax_pred, ax_sin):
        ax.set_yticks([])
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.tick_params(axis="x", bottom=False)

    im = ax_tr.imshow(
        ds.traces[:, order].T, origin="lower", aspect="auto",
        extent=[t_min[0], t_min[-1], 0, ds.N],
        cmap="inferno", vmin=-1, vmax=2.5,
    )
    for k in range(K - 1):
        boundary = np.searchsorted(labels[order], k + 1)
        ax_tr.axhline(boundary, color="white", lw=0.6, ls="--", alpha=0.7)
    ax_tr.invert_yaxis()
    ax_tr.set_ylabel("neuron (sorted by K=3 cluster)")
    ax_tr.set_xlabel("time (min)")
    ax_tr.set_xlim(t_min[0], t_min[-1])
    cb = fig.colorbar(im, cax=cax_tr)
    cb.set_label("z-scored F", fontsize=8)

    fig.suptitle(f"{code}: 5-feature RF predictor (OOF CV) vs target vs traces  "
                 f"(AUC={auc:.3f})", fontsize=11)
    out_dir = OUT_ROOT / code
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "20_final_predictor.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}  (AUC={auc:.3f})")


for code, suffix in DATASETS_TO_PLOT:
    plot_one(code, suffix)
