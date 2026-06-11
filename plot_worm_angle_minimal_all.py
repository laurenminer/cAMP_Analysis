"""
Generate the minimal sin(worm_angle) lag-shifted bar + flipped heatmap
(plot-15 style) for each of the 4 training animals.
"""

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

import alignment_utils as au
import feature_library as fl

DATA_ROOT = Path(
    "/store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed"
)
OUT_ROOT = Path(__file__).resolve().parent
RNG_SEED = 0
K = 3
SMOOTH_S = 10.0
LAG_S = 5.0

DATASETS = [
    ("2025-09-25-07", "_output_original"),
    ("2025-09-18-01", "_output"),
    ("2025-09-11-04", "_output"),
    ("2025-10-15-02", "_output"),
]


def make_plot(code: str, suffix: str):
    h5 = DATA_ROOT / f"{code}{suffix}" / f"{code}-data.h5"
    if not h5.exists():
        print(f"  [{code}] missing"); return
    ds = au.load_dataset(h5)
    t_min = ds.t / 60.0

    labels = au.cluster_neurons(ds.traces, K=K, random_state=RNG_SEED)
    order = np.argsort(labels)

    with h5py.File(h5, "r") as f:
        worm_angle = f["behavior/worm_angle"][...].astype(float)
    sin_wa = np.sin(worm_angle)
    w_frames = max(1, int(round(SMOOTH_S / ds.dt)))
    sin_wa_sm = fl.rolling_mean(sin_wa, w_frames)
    lag_frames = int(round(LAG_S / ds.dt))
    sin_wa_sm_lag = fl.time_lag(sin_wa_sm, lag_frames)

    fig = plt.figure(figsize=(11, 5.5))
    gs = fig.add_gridspec(
        nrows=3, ncols=2,
        width_ratios=[1.0, 0.025],
        height_ratios=[0.25, 0.20, 3.0],
        hspace=0.0, wspace=0.04,
    )
    ax_sin = fig.add_subplot(gs[0, 0])
    ax_tr = fig.add_subplot(gs[2, 0], sharex=ax_sin)
    cax_tr = fig.add_subplot(gs[2, 1])
    cax_sin = fig.add_subplot(gs[0, 1])

    sin_img = ax_sin.imshow(
        sin_wa_sm_lag.reshape(1, -1), aspect="auto", origin="lower",
        extent=[t_min[0], t_min[-1], 0, 1],
        cmap="RdBu_r", vmin=-1, vmax=1,
    )
    ax_sin.set_yticks([])
    ax_sin.set_ylabel(f"sin(worm_angle)\nsmW10s, lag +{int(LAG_S)}s",
                      rotation=0, ha="right", va="center", fontsize=9)
    plt.setp(ax_sin.get_xticklabels(), visible=False)
    ax_sin.tick_params(axis="x", bottom=False)
    cb_sin = fig.colorbar(sin_img, cax=cax_sin)
    cb_sin.set_label("sin(θ)", fontsize=8)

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

    fig.suptitle(f"{code}: sin(worm_angle) at lag +{int(LAG_S)}s + traces",
                 fontsize=10)
    out_dir = OUT_ROOT / code
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"15_worm_angle_only_lag{int(LAG_S)}s.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


for code, suffix in DATASETS:
    make_plot(code, suffix)
