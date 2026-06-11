"""
For 2025-09-25-07: plot
  - Discrete roam/dwell HMM bar (orange/blue)
  - Continuous P(roam) posterior bar on blue->white->orange diverging map
  - Continuous neural-HMM posterior bar on green->white->purple diverging map
  - Dominant ensemble bar (3-way categorical, blue/orange/green)
  - K=3-sorted neural trace heatmap
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import alignment_utils as au

DATASET_CODE = "2025-09-25-07"
H5_PATH = Path(
    "/store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed"
    f"/{DATASET_CODE}_output_original/{DATASET_CODE}-data.h5"
)
OUT_DIR = Path(__file__).resolve().parent / DATASET_CODE
OUT_DIR.mkdir(parents=True, exist_ok=True)

RNG_SEED = 0
K = 3

ROAM = "#cc5500"
DWELL = "#1a1aff"
NHMM0 = "#4daf4a"   # neural-HMM state 0 (green)
NHMM1 = "#984ea3"   # neural-HMM state 1 (purple)
ENS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]

posterior_cmap_beh = LinearSegmentedColormap.from_list(
    "dwell_roam", [DWELL, "#ffffff", ROAM], N=256,
)
posterior_cmap_neural = LinearSegmentedColormap.from_list(
    "nhmm0_nhmm1", [NHMM0, "#ffffff", NHMM1], N=256,
)

ds = au.load_dataset(H5_PATH)
t_min = ds.t / 60.0

# Behavioral HMM (fixed): Viterbi states + P(roam)
states_beh, p_roam = au.fit_behavior_hmm_fixed(ds.velocity, ds.ang_vel)

# Neural HMM: states + posterior (T, 2)
neural_states, neural_post = au.fit_neural_hmm(
    ds.traces, n_states=2, n_pcs=10, random_state=RNG_SEED,
)
p_nhmm1 = neural_post[:, 1]   # 0 -> green, 1 -> purple

# Neural clustering for dominant ensemble + heatmap row order
labels = au.cluster_neurons(ds.traces, K=K, random_state=RNG_SEED)
cmeans = au.cluster_mean_traces(ds.traces, labels)
dominant = np.argmax(cmeans, axis=1)
order = np.argsort(labels)

fig = plt.figure(figsize=(11, 7.0))
gs = fig.add_gridspec(
    nrows=4, ncols=2,
    width_ratios=[1.0, 0.025],
    height_ratios=[0.22, 0.22, 0.22, 3.0],
    hspace=0.35, wspace=0.04,
)
ax_pbeh = fig.add_subplot(gs[0, 0])
ax_pneural = fig.add_subplot(gs[1, 0], sharex=ax_pbeh)
ax_dom = fig.add_subplot(gs[2, 0], sharex=ax_pbeh)
ax_tr = fig.add_subplot(gs[3, 0], sharex=ax_pbeh)
cax_tr = fig.add_subplot(gs[3, 1])
cax_pbeh = fig.add_subplot(gs[0, 1])
cax_pneural = fig.add_subplot(gs[1, 1])

# 1) Continuous P(roam) bar
img_beh = ax_pbeh.imshow(
    p_roam.reshape(1, -1), aspect="auto", origin="lower",
    extent=[t_min[0], t_min[-1], 0, 1],
    cmap=posterior_cmap_beh, vmin=0.0, vmax=1.0,
)
ax_pbeh.set_yticks([])
ax_pbeh.set_ylabel("P(roam)",
                   rotation=0, ha="right", va="center", fontsize=9)
cb_pbeh = fig.colorbar(img_beh, cax=cax_pbeh, ticks=[0.0, 0.5, 1.0])
cb_pbeh.ax.set_yticklabels(["dwell", "—", "roam"], fontsize=8)

# 2) Continuous neural-HMM posterior bar
img_neural = ax_pneural.imshow(
    p_nhmm1.reshape(1, -1), aspect="auto", origin="lower",
    extent=[t_min[0], t_min[-1], 0, 1],
    cmap=posterior_cmap_neural, vmin=0.0, vmax=1.0,
)
ax_pneural.set_yticks([])
ax_pneural.set_ylabel("P(neural\nHMM state 1)",
                      rotation=0, ha="right", va="center", fontsize=9)
cb_pneural = fig.colorbar(img_neural, cax=cax_pneural, ticks=[0.0, 0.5, 1.0])
cb_pneural.ax.set_yticklabels(["state 0", "—", "state 1"], fontsize=8)

# 3) Dominant ensemble bar (categorical, 3-way)
for i in range(len(dominant) - 1):
    ax_dom.axvspan(t_min[i], t_min[i + 1],
                   color=ENS_COLORS[int(dominant[i])])
ax_dom.set_yticks([])
ax_dom.set_ylabel("dominant\nensemble",
                  rotation=0, ha="right", va="center", fontsize=9)

for ax in (ax_pbeh, ax_pneural, ax_dom):
    plt.setp(ax.get_xticklabels(), visible=False)
    ax.tick_params(axis="x", bottom=False)

# 5) Neural trace heatmap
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
    f"{DATASET_CODE}: behavioral HMM + neural HMM posteriors + dominant ensemble + traces",
    fontsize=10,
)
out_path = OUT_DIR / "21_posterior_overlay.png"
fig.savefig(out_path, bbox_inches="tight", dpi=150)
print(f"saved {out_path}")
plt.close(fig)
