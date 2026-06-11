"""
For each of the 4 sampled datasets, generate a plot-15-style figure:
the best sin(worm_angle) variant + the top-1 predictor (if different),
each lag-tuned, stacked above the sorted neural trace heatmap.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import alignment_utils as au
import feature_library as fl

DATA_ROOT = Path(
    "/store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed"
)
OUT_ROOT = Path(__file__).resolve().parent
CODES = [
    "2025-09-12-01",
    "2025-09-18-01",
    "2025-09-18-17",
    "2025-10-15-02",
]
RNG_SEED = 0
K = 3
N_PCS = 10
LAG_SCAN_S = np.arange(-30, 31, 1)


def auc_binary(x, y):
    mask = ~np.isnan(x)
    if mask.sum() < 50 or len(np.unique(y[mask])) < 2:
        return np.nan
    a = roc_auc_score(y[mask], x[mask])
    return float(max(a, 1 - a))


def optimal_lag(feature_vals, y, dt, lags_s):
    aucs = np.full(len(lags_s), np.nan)
    for i, L in enumerate(lags_s):
        xs = fl.time_lag(feature_vals, int(round(L / dt)))
        aucs[i] = auc_binary(xs, y)
    idx = int(np.nanargmax(aucs))
    return float(lags_s[idx]), float(aucs[idx])


def make_plot(code: str):
    h5 = DATA_ROOT / f"{code}_output" / f"{code}-data.h5"
    if not h5.exists():
        print(f"  [{code}] missing")
        return
    print(f"\n=== {code} ===")
    ds = au.load_dataset(h5)
    t_min = ds.t / 60.0

    labels = au.cluster_neurons(ds.traces, K=K, random_state=RNG_SEED)
    order = np.argsort(labels)

    neural_states, _ = au.fit_neural_hmm(
        ds.traces, n_states=2, n_pcs=N_PCS, random_state=RNG_SEED
    )
    y = neural_states.astype(int)

    features, _ = fl.build_feature_library(ds, h5, random_state=RNG_SEED)

    rank_csv = OUT_ROOT / code / "behavior_search" / "A3_univariate_full_ranking.csv"
    ranking = pd.read_csv(rank_csv).sort_values("auc", ascending=False)
    top1_name = ranking.iloc[0]["feature"]
    top1_auc_zero = ranking.iloc[0]["auc"]
    sin_mask = ranking["feature"].str.startswith("sin_worm_angle")
    sin_best_name = ranking[sin_mask].iloc[0]["feature"]
    sin_best_auc_zero = ranking[sin_mask].iloc[0]["auc"]
    sin_rank = int(ranking["feature"].reset_index(drop=True)
                   [ranking["feature"].values == sin_best_name].index[0]) + 1
    print(f"  top-1: {top1_name}  (zero-lag AUC={top1_auc_zero:.3f})")
    print(f"  best sin: {sin_best_name}  (rank={sin_rank}, "
          f"zero-lag AUC={sin_best_auc_zero:.3f})")

    # Lag-tune both
    top1_vals = features[top1_name].values
    sin_vals = features[sin_best_name].values
    top1_lag, top1_auc = optimal_lag(top1_vals, y, ds.dt, LAG_SCAN_S)
    sin_lag, sin_auc = optimal_lag(sin_vals, y, ds.dt, LAG_SCAN_S)
    print(f"  top-1 optimal lag = {top1_lag:+.0f}s (AUC {top1_auc:.3f})")
    print(f"  sin optimal lag = {sin_lag:+.0f}s (AUC {sin_auc:.3f})")

    top1_shifted = fl.time_lag(top1_vals, int(round(top1_lag / ds.dt)))
    sin_shifted = fl.time_lag(sin_vals, int(round(sin_lag / ds.dt)))

    # If top-1 IS sin_worm_angle, only one bar; else two bars
    show_both = top1_name != sin_best_name

    n_bars = 2 if show_both else 1
    fig = plt.figure(figsize=(11, 5.0 + 0.6 * n_bars))
    height_ratios = [0.25] * n_bars + [0.20, 3.0]
    gs = fig.add_gridspec(
        nrows=n_bars + 2, ncols=2,
        width_ratios=[1.0, 0.025],
        height_ratios=height_ratios,
        hspace=0.0, wspace=0.04,
    )
    if show_both:
        ax_top = fig.add_subplot(gs[0, 0])
        ax_sin = fig.add_subplot(gs[1, 0], sharex=ax_top)
    else:
        ax_sin = fig.add_subplot(gs[0, 0])
        ax_top = None
    ax_tr = fig.add_subplot(gs[-1, 0], sharex=ax_sin)
    cax_tr = fig.add_subplot(gs[-1, 1])
    cax_sin = fig.add_subplot(gs[n_bars - 1, 1])  # colorbar for the bottom bar

    def _z_norm(x):
        m = ~np.isnan(x)
        if not m.any():
            return x
        mean = np.nanmean(x)
        std = np.nanstd(x)
        return (x - mean) / (std if std > 0 else 1.0)

    # top-1 predictor bar (if different from sin)
    if show_both:
        z = _z_norm(top1_shifted)
        lim = max(2.5, float(np.nanpercentile(np.abs(z), 98) or 2.5))
        ax_top.imshow(
            z.reshape(1, -1), aspect="auto", origin="lower",
            extent=[t_min[0], t_min[-1], 0, 1],
            cmap="RdBu_r", vmin=-lim, vmax=lim,
        )
        ax_top.set_yticks([])
        ax_top.set_ylabel(
            f"top-1: {top1_name[:30]}\nlag {int(top1_lag):+d}s, AUC {top1_auc:.2f}",
            rotation=0, ha="right", va="center", fontsize=8,
        )
        plt.setp(ax_top.get_xticklabels(), visible=False)
        ax_top.tick_params(axis="x", bottom=False)

    # sin(worm_angle) bar (always shown)
    sin_img = ax_sin.imshow(
        sin_shifted.reshape(1, -1), aspect="auto", origin="lower",
        extent=[t_min[0], t_min[-1], 0, 1],
        cmap="RdBu_r", vmin=-1, vmax=1,
    )
    ax_sin.set_yticks([])
    ax_sin.set_ylabel(
        f"{sin_best_name[:24]}\nlag {int(sin_lag):+d}s, "
        f"AUC {sin_auc:.2f} (rank {sin_rank})",
        rotation=0, ha="right", va="center", fontsize=8,
    )
    plt.setp(ax_sin.get_xticklabels(), visible=False)
    ax_sin.tick_params(axis="x", bottom=False)
    cb_sin = fig.colorbar(sin_img, cax=cax_sin)
    cb_sin.set_label("sin(θ)" if "sin_worm" in sin_best_name else "z",
                     fontsize=8)

    # heatmap with flipped y-axis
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

    fig.suptitle(
        f"{code}: best predictor + sin(worm_angle) (lag-tuned) vs sorted traces",
        fontsize=10,
    )
    out_dir = OUT_ROOT / code
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "16_top_predictor_alignment.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    print(f"  saved {out_path}")
    plt.close(fig)


for code in CODES:
    make_plot(code)
