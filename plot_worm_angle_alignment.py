"""
Focused visualization: neural HMM + dominant ensemble + sin(worm_angle) +
sorted neural trace heatmap, sharing a single time axis.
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

ds = au.load_dataset(H5_PATH)
t_min = ds.t / 60.0

# Neural representations
labels = au.cluster_neurons(ds.traces, K=K, random_state=RNG_SEED)
order = np.argsort(labels)
cmeans = au.cluster_mean_traces(ds.traces, labels)
dominant_ensemble = np.argmax(cmeans, axis=1)
neural_states, _ = au.fit_neural_hmm(
    ds.traces, n_states=2, n_pcs=10, random_state=RNG_SEED
)

# sin(worm_angle) smoothed at 10s — the top univariate predictor
with h5py.File(H5_PATH, "r") as f:
    worm_angle = f["behavior/worm_angle"][...].astype(float)
sin_wa = np.sin(worm_angle)
w_frames = max(1, int(round(SMOOTH_S / ds.dt)))
sin_wa_sm = fl.rolling_mean(sin_wa, w_frames)

ENS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
NHMM_COLORS = ["#4daf4a", "#984ea3"]

fig = plt.figure(figsize=(11, 6))
gs = fig.add_gridspec(
    nrows=4, ncols=2,
    width_ratios=[1.0, 0.025],
    height_ratios=[0.25, 0.25, 0.25, 3.0],
    hspace=0.02, wspace=0.04,
)
ax_nhmm = fig.add_subplot(gs[0, 0])
ax_arg = fig.add_subplot(gs[1, 0], sharex=ax_nhmm)
ax_sin = fig.add_subplot(gs[2, 0], sharex=ax_nhmm)
ax_tr = fig.add_subplot(gs[3, 0], sharex=ax_nhmm)
cax_tr = fig.add_subplot(gs[3, 1])
cax_sin = fig.add_subplot(gs[2, 1])

# Neural HMM — categorical bar (top)
for i in range(len(neural_states) - 1):
    ax_nhmm.axvspan(t_min[i], t_min[i + 1],
                    color=NHMM_COLORS[int(neural_states[i])])
ax_nhmm.set_yticks([])
ax_nhmm.set_ylabel("neural\nHMM",
                   rotation=0, ha="right", va="center", fontsize=9)
plt.setp(ax_nhmm.get_xticklabels(), visible=False)
ax_nhmm.tick_params(axis="x", bottom=False)

# Dominant ensemble — categorical bar
for i in range(len(dominant_ensemble) - 1):
    ax_arg.axvspan(t_min[i], t_min[i + 1],
                   color=ENS_COLORS[int(dominant_ensemble[i])])
ax_arg.set_yticks([])
ax_arg.set_ylabel("dominant\nensemble",
                  rotation=0, ha="right", va="center", fontsize=9)
plt.setp(ax_arg.get_xticklabels(), visible=False)
ax_arg.tick_params(axis="x", bottom=False)

# sin(worm_angle) — continuous diverging colormap bar (just above heatmap)
sin_img = ax_sin.imshow(
    sin_wa_sm.reshape(1, -1),
    aspect="auto", origin="lower",
    extent=[t_min[0], t_min[-1], 0, 1],
    cmap="RdBu_r", vmin=-1, vmax=1,
)
ax_sin.set_yticks([])
ax_sin.set_ylabel("sin(worm_angle)\nsmoothed 10s",
                  rotation=0, ha="right", va="center", fontsize=9)
plt.setp(ax_sin.get_xticklabels(), visible=False)
ax_sin.tick_params(axis="x", bottom=False)
cb_sin = fig.colorbar(sin_img, cax=cax_sin)
cb_sin.set_label("sin(θ)", fontsize=8)

# Heatmap of sorted neural traces (bottom, keeps its x-axis)
im = ax_tr.imshow(
    ds.traces[:, order].T, origin="lower", aspect="auto",
    extent=[t_min[0], t_min[-1], 0, ds.N],
    cmap="inferno", vmin=-1, vmax=2.5,
)
for k in range(K - 1):
    boundary = np.searchsorted(labels[order], k + 1)
    ax_tr.axhline(boundary, color="white", lw=0.6, ls="--", alpha=0.7)
ax_tr.set_ylabel("neuron (sorted by K=3 cluster)")
ax_tr.set_xlabel("time (min)")
ax_tr.set_xlim(t_min[0], t_min[-1])

cb = fig.colorbar(im, cax=cax_tr)
cb.set_label("z-scored F", fontsize=8)

fig.suptitle(f"{DATASET_CODE}: sin(worm_angle) vs neural state vs traces",
             fontsize=11)
out_path = OUT_DIR / "12_worm_angle_alignment.png"
fig.savefig(out_path, bbox_inches="tight", dpi=150)
print(f"saved {out_path}")
plt.close(fig)
