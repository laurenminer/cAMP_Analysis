"""
Comparison figure: sin(worm_angle) at zero lag vs +7 s lag, stacked between
the neural HMM bar (top) and the trace heatmap (bottom). Positive lag pulls
*future* behavior to the present time axis — so if the lag-shifted bar
visibly aligns better with the neural HMM than the zero-lag bar does, the
neural signal precedes the behavior by that lag.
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
LAG_S = 5.0   # try a smaller lag than the +7s optimum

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

# sin(worm_angle), smoothed and lag-shifted
with h5py.File(H5_PATH, "r") as f:
    worm_angle = f["behavior/worm_angle"][...].astype(float)
sin_wa = np.sin(worm_angle)
w_frames = max(1, int(round(SMOOTH_S / ds.dt)))
sin_wa_sm = fl.rolling_mean(sin_wa, w_frames)
lag_frames = int(round(LAG_S / ds.dt))
sin_wa_sm_lag = fl.time_lag(sin_wa_sm, lag_frames)

ENS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
NHMM_COLORS = ["#4daf4a", "#984ea3"]

fig = plt.figure(figsize=(11, 6.5))
gs = fig.add_gridspec(
    nrows=5, ncols=2,
    width_ratios=[1.0, 0.025],
    height_ratios=[0.25, 0.25, 0.25, 0.25, 3.0],
    hspace=0.02, wspace=0.04,
)
ax_nhmm = fig.add_subplot(gs[0, 0])
ax_arg = fig.add_subplot(gs[1, 0], sharex=ax_nhmm)
ax_sin0 = fig.add_subplot(gs[2, 0], sharex=ax_nhmm)
ax_sinL = fig.add_subplot(gs[3, 0], sharex=ax_nhmm)
ax_tr = fig.add_subplot(gs[4, 0], sharex=ax_nhmm)
cax_tr = fig.add_subplot(gs[4, 1])
cax_sin = fig.add_subplot(gs[3, 1])

# Neural HMM
for i in range(len(neural_states) - 1):
    ax_nhmm.axvspan(t_min[i], t_min[i + 1],
                    color=NHMM_COLORS[int(neural_states[i])])
ax_nhmm.set_yticks([])
ax_nhmm.set_ylabel("neural\nHMM",
                   rotation=0, ha="right", va="center", fontsize=9)

# Dominant ensemble
for i in range(len(dominant_ensemble) - 1):
    ax_arg.axvspan(t_min[i], t_min[i + 1],
                   color=ENS_COLORS[int(dominant_ensemble[i])])
ax_arg.set_yticks([])
ax_arg.set_ylabel("dominant\nensemble",
                  rotation=0, ha="right", va="center", fontsize=9)

# sin(worm_angle) — zero lag
ax_sin0.imshow(
    sin_wa_sm.reshape(1, -1),
    aspect="auto", origin="lower",
    extent=[t_min[0], t_min[-1], 0, 1],
    cmap="RdBu_r", vmin=-1, vmax=1,
)
ax_sin0.set_yticks([])
ax_sin0.set_ylabel("sin(worm_angle)\nsmW10s, lag 0",
                   rotation=0, ha="right", va="center", fontsize=9)

# sin(worm_angle) — lag +7 s (future behavior pulled to present time axis)
sin_img = ax_sinL.imshow(
    sin_wa_sm_lag.reshape(1, -1),
    aspect="auto", origin="lower",
    extent=[t_min[0], t_min[-1], 0, 1],
    cmap="RdBu_r", vmin=-1, vmax=1,
)
ax_sinL.set_yticks([])
ax_sinL.set_ylabel(f"sin(worm_angle)\nsmW10s, lag +{int(LAG_S)}s",
                   rotation=0, ha="right", va="center", fontsize=9)
cb_sin = fig.colorbar(sin_img, cax=cax_sin)
cb_sin.set_label("sin(θ)", fontsize=8)

# Suppress x-tick labels on every bar
for ax in (ax_nhmm, ax_arg, ax_sin0, ax_sinL):
    plt.setp(ax.get_xticklabels(), visible=False)
    ax.tick_params(axis="x", bottom=False)

# Heatmap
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

fig.suptitle(
    f"{DATASET_CODE}: zero-lag vs +{int(LAG_S)} s lag of sin(worm_angle)\n"
    f"(positive lag pulls future behavior to present; better alignment with "
    f"neural HMM ⇒ neural signal precedes behavior)",
    fontsize=10,
)
out_path = OUT_DIR / f"13_worm_angle_lag_comparison_{int(LAG_S)}s.png"
fig.savefig(out_path, bbox_inches="tight", dpi=150)
print(f"saved {out_path}")
plt.close(fig)
