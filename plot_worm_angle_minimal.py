"""
Minimal alignment figure: sin(worm_angle) lag-shifted bar above a
y-flipped trace heatmap. No neural HMM bar; gap between bar and heatmap
so labels don't overlap.
"""

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

import alignment_utils as au
import feature_library as fl

DATASET_CODE = "2025-09-25-07"
DATA_ROOT = Path(
    "/store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed"
)
H5_PATH = DATA_ROOT / f"{DATASET_CODE}_output_original" / f"{DATASET_CODE}-data.h5"
OUT_DIR = Path(__file__).resolve().parent / DATASET_CODE
OUT_DIR.mkdir(parents=True, exist_ok=True)

RNG_SEED = 0
K = 3
SMOOTH_S = 10.0
LAG_S = 5.0

ds = au.load_dataset(H5_PATH)
t_min = ds.t / 60.0

labels = au.cluster_neurons(ds.traces, K=K, random_state=RNG_SEED)
order = np.argsort(labels)

with h5py.File(H5_PATH, "r") as f:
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
    height_ratios=[0.25, 0.20, 3.0],   # middle row is an empty spacer
    hspace=0.0, wspace=0.04,
)
ax_sinL = fig.add_subplot(gs[0, 0])
ax_tr = fig.add_subplot(gs[2, 0], sharex=ax_sinL)
cax_tr = fig.add_subplot(gs[2, 1])
cax_sin = fig.add_subplot(gs[0, 1])

# sin(worm_angle), lag-shifted
sin_img = ax_sinL.imshow(
    sin_wa_sm_lag.reshape(1, -1),
    aspect="auto", origin="lower",
    extent=[t_min[0], t_min[-1], 0, 1],
    cmap="RdBu_r", vmin=-1, vmax=1,
)
ax_sinL.set_yticks([])
ax_sinL.set_ylabel(f"sin(worm_angle)\nsmW10s, lag +{int(LAG_S)}s",
                   rotation=0, ha="right", va="center", fontsize=9)
plt.setp(ax_sinL.get_xticklabels(), visible=False)
ax_sinL.tick_params(axis="x", bottom=False)
cb_sin = fig.colorbar(sin_img, cax=cax_sin)
cb_sin.set_label("sin(θ)", fontsize=8)

# Heatmap with flipped y-axis (0 at top, N at bottom)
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
    f"{DATASET_CODE}: sin(worm_angle) at lag +{int(LAG_S)}s + traces",
    fontsize=10,
)
out_path = OUT_DIR / f"15_worm_angle_only_lag{int(LAG_S)}s.png"
fig.savefig(out_path, bbox_inches="tight", dpi=150)
print(f"saved {out_path}")
plt.close(fig)
