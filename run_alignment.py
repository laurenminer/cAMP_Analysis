"""
Driver script: neural ↔ behavioral state alignment for one dataset.

Run as a Python script, or step through # %% cells in VS Code's interactive
window. All outputs land in cAMP_Analysis/<DATASET_CODE>/.
"""

# %% Cell 1 — imports, config, output dir
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import alignment_utils as au

# --- choose dataset ---
DATASET_CODE = "2025-09-25-07"
DATA_ROOT = Path("/store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed")
H5_PATH = DATA_ROOT / f"{DATASET_CODE}_output_original" / f"{DATASET_CODE}-data.h5"

OUT_DIR = Path(__file__).resolve().parent / DATASET_CODE
OUT_DIR.mkdir(exist_ok=True)

RNG_SEED = 0
K = 3
MAX_LAG_S = 30.0
SET_POINT = 350.0   # threshold slope for behavioral HMM (was 450 in prior pipeline)

sns.set_context("paper")
plt.rcParams["figure.dpi"] = 120


def save(fig: plt.Figure, name: str) -> Path:
    p = OUT_DIR / name
    fig.savefig(p, bbox_inches="tight", dpi=150)
    print(f"  saved {p}")
    return p


# %% Cell 2 — load dataset
ds = au.load_dataset(H5_PATH)
T_min = ds.duration_s / 60.0
print(f"T = {ds.T} frames, N = {ds.N} neurons, dt = {ds.dt:.4f} s, "
      f"duration = {ds.duration_s:.1f} s ({T_min:.2f} min)")
assert abs(T_min - 8.0) / 8.0 < 0.05, "duration deviates >5% from 8 min"
t_min = ds.t / 60.0


# %% Cell 3 — reproduction figure (sorted K=3 heatmap)
labels = au.cluster_neurons(ds.traces, K=K, random_state=RNG_SEED)
order = np.argsort(labels)
ang_deg = np.degrees(ds.ang_vel)

# fit fixed-mode HMM here so we can paint state bar on the reproduction figure
states_for_repro, _ = au.fit_behavior_hmm_fixed(ds.velocity, ds.ang_vel, set_point=SET_POINT)
# neural state for visualization: which ensemble's mean activity dominates at
# each timepoint (argmax over K ensembles).
cmeans_repro = au.cluster_mean_traces(ds.traces, labels)
neural_argmax_repro = np.argmax(cmeans_repro, axis=1)
# also: 2-state neural HMM for slow neural state structure
nhmm_repro, _ = au.fit_neural_hmm(ds.traces, n_states=2, n_pcs=10,
                                  random_state=RNG_SEED)

ENS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]   # ensemble 0, 1, 2
NHMM_COLORS = ["#4daf4a", "#984ea3"]              # neural HMM 0, 1

# Dedicated colorbar column so the heatmap doesn't shrink relative to the
# trace/state-bar axes above it.
fig = plt.figure(figsize=(10, 7))
gs = fig.add_gridspec(
    nrows=6, ncols=2,
    width_ratios=[1.0, 0.025],
    height_ratios=[1, 1, 0.2, 0.2, 0.2, 3],
    hspace=0.15, wspace=0.04,
)
ax_ang = fig.add_subplot(gs[0, 0])
ax_vel = fig.add_subplot(gs[1, 0], sharex=ax_ang)
ax_beh = fig.add_subplot(gs[2, 0], sharex=ax_ang)
ax_arg = fig.add_subplot(gs[3, 0], sharex=ax_ang)
ax_nhmm = fig.add_subplot(gs[4, 0], sharex=ax_ang)
ax_tr = fig.add_subplot(gs[5, 0], sharex=ax_ang)
cax = fig.add_subplot(gs[5, 1])

ax_ang.plot(t_min, ang_deg, color="black", lw=0.9)
ax_ang.axhline(0, color="gray", lw=0.6, ls="--")
lim = float(np.percentile(np.abs(ang_deg), 99))
ax_ang.set_ylim(-lim, lim)
ax_ang.set_ylabel("angular\nspeed (deg/s)")

ax_vel.plot(t_min, ds.velocity, color="black", lw=0.9)
ax_vel.set_ylabel("velocity\n(mm/s)")

# behavioral state bar
for i in range(len(states_for_repro) - 1):
    if states_for_repro[i] == 1:
        ax_beh.axvspan(t_min[i], t_min[i + 1], color="#cc5500")
    elif states_for_repro[i] == 2:
        ax_beh.axvspan(t_min[i], t_min[i + 1], color="#1a1aff")
ax_beh.set_yticks([])
ax_beh.set_ylabel("roam/\ndwell", rotation=0, ha="right", va="center")

# neural-ensemble dominance bar (argmax over K)
for i in range(len(neural_argmax_repro) - 1):
    ax_arg.axvspan(t_min[i], t_min[i + 1],
                   color=ENS_COLORS[int(neural_argmax_repro[i])])
ax_arg.set_yticks([])
ax_arg.set_ylabel("dominant\nensemble", rotation=0, ha="right", va="center")

# 2-state neural HMM bar
for i in range(len(nhmm_repro) - 1):
    ax_nhmm.axvspan(t_min[i], t_min[i + 1],
                    color=NHMM_COLORS[int(nhmm_repro[i])])
ax_nhmm.set_yticks([])
ax_nhmm.set_ylabel("neural\nHMM", rotation=0, ha="right", va="center")

im = ax_tr.imshow(
    ds.traces[:, order].T, origin="lower", aspect="auto",
    extent=[t_min[0], t_min[-1], 0, ds.N],
    cmap="inferno", vmin=-1, vmax=2.5,
)
# cluster boundaries
for k in range(K - 1):
    boundary = np.searchsorted(labels[order], k + 1)
    ax_tr.axhline(boundary, color="white", lw=0.6, ls="--", alpha=0.7)
ax_tr.set_ylabel("neuron (sorted by K=3 cluster)")
ax_tr.set_xlabel("time (min)")

# Match x-limits across all axes so state bars don't extend past the data.
ax_ang.set_xlim(t_min[0], t_min[-1])

cb = fig.colorbar(im, cax=cax)
cb.set_label("z-scored F")

fig.suptitle(f"{DATASET_CODE}: behavior + neural state + sorted neural activity (K={K})")
save(fig, "01_reproduction_heatmap.png")
plt.close(fig)


# %% Cell 4 — K selection diagnostics
diag = au.validate_cluster_count(ds.traces, Ks=range(2, 7), n_seeds=5)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
axes[0].plot(diag["K"], diag["wcss"], "o-")
axes[0].set_xlabel("K"); axes[0].set_ylabel("WCSS (inertia)"); axes[0].set_title("Elbow")
axes[1].plot(diag["K"], diag["silhouette"], "o-")
axes[1].set_xlabel("K"); axes[1].set_ylabel("silhouette (corr-dist)")
axes[1].set_title("Silhouette")
axes[2].plot(diag["K"], diag["ari_stability"], "o-")
axes[2].set_xlabel("K"); axes[2].set_ylabel("mean ARI across seeds")
axes[2].set_title("Stability")
for ax in axes:
    ax.axvline(K, color="C3", ls="--", alpha=0.4)
fig.suptitle("Cluster-count diagnostics on NEURON × time matrix")
fig.tight_layout()
save(fig, "02_K_selection_diagnostics.png")
plt.close(fig)
print(pd.DataFrame({k: v for k, v in diag.items() if k != "labels_by_K"}))


# %% Cell 5 — Behavioral HMM (fixed)
states_fix, post_roam_fix = au.fit_behavior_hmm_fixed(ds.velocity, ds.ang_vel, set_point=SET_POINT)
roam_frac_fix = float(np.mean(states_fix == 1))
print(f"fixed-HMM roam fraction = {roam_frac_fix:.3f}")

def _plot_behavior_panel(states, post_roam, mode_name, fname):
    fig, axes = plt.subplots(
        4, 1, figsize=(10, 5),
        gridspec_kw={"height_ratios": [1, 1, 0.3, 0.6], "hspace": 0.15},
        sharex=True,
    )
    ax_ang, ax_vel, ax_state, ax_post = axes
    ax_ang.plot(t_min, ang_deg, color="black", lw=0.9)
    ax_ang.axhline(0, color="gray", lw=0.6, ls="--")
    ax_ang.set_ylim(-lim, lim); ax_ang.set_ylabel("angular\nspeed (deg/s)")
    ax_vel.plot(t_min, ds.velocity, color="black", lw=0.9)
    ax_vel.set_ylabel("velocity\n(mm/s)")
    # state bar
    for i in range(len(states) - 1):
        if states[i] == 1:
            ax_state.axvspan(t_min[i], t_min[i + 1], color="#cc5500")
        elif states[i] == 2:
            ax_state.axvspan(t_min[i], t_min[i + 1], color="#1a1aff")
    ax_state.set_yticks([])
    ax_state.set_ylabel("roam/\ndwell", rotation=0, ha="right", va="center")
    ax_post.plot(t_min, post_roam, color="C2", lw=1.0)
    ax_post.set_ylim(-0.05, 1.05)
    ax_post.set_ylabel("P(roam)")
    ax_post.set_xlabel("time (min)")
    fig.suptitle(f"{DATASET_CODE}: behavioral HMM — {mode_name}")
    save(fig, fname)
    plt.close(fig)


_plot_behavior_panel(states_fix, post_roam_fix, "fixed", "03_behavior_hmm_fixed.png")


# --- behavior-HMM diagnostic: does the threshold line actually separate data? ---
speed_abs = np.abs(ds.velocity)
angspeed_abs_deg = np.degrees(np.abs(ds.ang_vel))

fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1]})

# panel 1: 2D histogram of (|angspeed|, |speed|) with threshold lines for several setPoints
ax = axes[0]
xmax = float(np.percentile(angspeed_abs_deg, 99.5))
ymax = float(np.percentile(speed_abs, 99.5))
bins_x = np.linspace(0, xmax, 40)
bins_y = np.linspace(0, ymax, 40)
H, xedges, yedges = np.histogram2d(angspeed_abs_deg, speed_abs, bins=[bins_x, bins_y])
H = H / H.sum()
im = ax.imshow(H.T, origin="lower", aspect="auto",
               extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
               cmap="hot")
x_line = np.linspace(0, xmax, 200)
for sp, ls in zip([250, 350, 450, 550], ["-", "--", "-.", ":"]):
    ax.plot(x_line, x_line / sp + au.FIXED_INTERCEPT, ls=ls, color="cyan", lw=1.4,
            label=f"setPoint = {sp}")
ax.set_xlabel("|angular speed| (deg/s)")
ax.set_ylabel("|speed| (mm/s)")
ax.set_title("Behavior occupancy with HMM boundary lines")
ax.legend(loc="upper right", fontsize=8)
plt.colorbar(im, ax=ax, label="fraction of frames")

# panel 2: same scatter colored by fixed-HMM Viterbi
ax = axes[1]
mask_roam = states_fix == 1
ax.scatter(angspeed_abs_deg[mask_roam], speed_abs[mask_roam],
           s=8, color="#cc5500", alpha=0.5, label="roam (Viterbi)")
ax.scatter(angspeed_abs_deg[~mask_roam], speed_abs[~mask_roam],
           s=8, color="#1a1aff", alpha=0.5, label="dwell (Viterbi)")
ax.plot(x_line, x_line / SET_POINT + au.FIXED_INTERCEPT,
        color="black", lw=1.4,
        label=f"threshold (setPoint={SET_POINT:.0f}, "
              f"intercept={au.FIXED_INTERCEPT})")
ax.set_xlim(0, xmax)
ax.set_ylim(0, ymax)
ax.set_xlabel("|angular speed| (deg/s)")
ax.set_ylabel("|speed| (mm/s)")
ax.set_title("Frames colored by fixed-HMM Viterbi state")
ax.legend(loc="upper right", fontsize=8)

fig.suptitle(f"{DATASET_CODE}: behavioral HMM threshold diagnostic")
fig.tight_layout()
save(fig, "03b_behavior_threshold_diagnostic.png")
plt.close(fig)


# %% Cell 6 — Behavioral HMM (refit per-animal)
states_ref, post_roam_ref = au.fit_behavior_hmm_refit(
    ds.velocity, ds.ang_vel, random_state=RNG_SEED
)
roam_frac_ref = float(np.mean(states_ref == 1))
print(f"refit-HMM roam fraction = {roam_frac_ref:.3f}")
_plot_behavior_panel(states_ref, post_roam_ref, "refit", "04_behavior_hmm_refit.png")


# %% Cell 7 — Fixed vs refit comparison
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(states_fix.astype(int), states_ref.astype(int), labels=[1, 2])
r_post = float(np.corrcoef(post_roam_fix, post_roam_ref)[0, 1])

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
sns.heatmap(
    cm, annot=True, fmt="d", cbar=False, cmap="Blues",
    xticklabels=["roam", "dwell"], yticklabels=["roam", "dwell"],
    ax=axes[0],
)
axes[0].set_xlabel("refit"); axes[0].set_ylabel("fixed")
axes[0].set_title(f"Viterbi confusion (kappa = "
                  f"{au.cohen_kappa_aligned(states_fix, states_ref):.2f})")
axes[1].scatter(post_roam_fix, post_roam_ref, s=4, alpha=0.5)
axes[1].plot([0, 1], [0, 1], "k--", lw=0.7)
axes[1].set_xlabel("P(roam | fixed)"); axes[1].set_ylabel("P(roam | refit)")
axes[1].set_title(f"posterior agreement (r = {r_post:.2f})")
fig.tight_layout()
save(fig, "05_hmm_modes_comparison.png")
plt.close(fig)


# %% Cell 8 — cluster-mean traces over time
cmeans = au.cluster_mean_traces(ds.traces, labels)  # (T, K)

fig, axes = plt.subplots(
    K + 1, 1, figsize=(10, 1.2 * (K + 1)),
    gridspec_kw={"height_ratios": [1] * K + [0.3], "hspace": 0.1},
    sharex=True,
)
colors = ["C0", "C1", "C2"]
for k in range(K):
    axes[k].plot(t_min, cmeans[:, k], color=colors[k], lw=1.0)
    axes[k].set_ylabel(f"ensemble {k}\nmean z-F")
    axes[k].axhline(0, color="gray", lw=0.4, ls=":")
ax_state = axes[-1]
for i in range(len(states_fix) - 1):
    if states_fix[i] == 1:
        ax_state.axvspan(t_min[i], t_min[i + 1], color="#cc5500")
    elif states_fix[i] == 2:
        ax_state.axvspan(t_min[i], t_min[i + 1], color="#1a1aff")
ax_state.set_yticks([]); ax_state.set_xlabel("time (min)")
ax_state.set_ylabel("roam/\ndwell", rotation=0, ha="right", va="center")
fig.suptitle(f"{DATASET_CODE}: ensemble-mean traces vs behavioral state (fixed HMM)")
save(fig, "06_ensemble_traces.png")
plt.close(fig)


# %% Cell 9 — Zero-lag alignment table
def zero_lag_metrics(post_roam, states, mode_name):
    pearsons = au.pearson_cluster_vs_posterior(cmeans, post_roam)
    neural_argmax = np.argmax(cmeans, axis=1)
    mi = au.mutual_info_argmax_vs_state(neural_argmax, states.astype(int))
    kappa = au.cohen_kappa_aligned(neural_argmax, states.astype(int))
    rows = [
        {"mode": mode_name, "metric": "Pearson_ensemble_vs_post_roam",
         "ensemble": k, "value": float(pearsons[k])}
        for k in range(K)
    ]
    rows += [
        {"mode": mode_name, "metric": "MI(argmax_ensemble, beh_state)",
         "ensemble": -1, "value": mi},
        {"mode": mode_name, "metric": "Kappa(argmax_ensemble, beh_state)",
         "ensemble": -1, "value": kappa},
    ]
    return rows

rows = (zero_lag_metrics(post_roam_fix, states_fix, "fixed")
        + zero_lag_metrics(post_roam_ref, states_ref, "refit"))
zero_lag_df = pd.DataFrame(rows)
zero_lag_df.to_csv(OUT_DIR / "07_zero_lag_metrics.csv", index=False)
print(zero_lag_df)

plot_df = zero_lag_df.copy()
plot_df["series"] = plot_df.apply(
    lambda r: f"{r['mode']}|ens{r['ensemble']}" if r["ensemble"] >= 0
    else r["mode"],
    axis=1,
)
fig, ax = plt.subplots(figsize=(8, 3.2))
sns.barplot(data=plot_df, x="metric", y="value", hue="series", ax=ax)
ax.tick_params(axis="x", rotation=20)
for lbl in ax.get_xticklabels():
    lbl.set_ha("right")
ax.set_title("Zero-lag alignment metrics")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
fig.tight_layout()
save(fig, "07_zero_lag_metrics.png")
plt.close(fig)


# %% Cell 10 — Lagged cross-correlation with circular-shift null
fig, axes = plt.subplots(K, 2, figsize=(11, 2.2 * K), sharex=True, sharey=True)
peak_table = []
for col, (mode_name, post) in enumerate(
    [("fixed", post_roam_fix), ("refit", post_roam_ref)]
):
    for k in range(K):
        ax = axes[k, col]
        lags_s, corr = au.lagged_xcorr(
            cmeans[:, k], post, dt=ds.dt, max_lag_s=MAX_LAG_S
        )
        # null envelope (smaller n for speed; bump to 1000 later if needed)
        _, lo, hi = au.circshift_null_xcorr(
            cmeans[:, k], post, dt=ds.dt, max_lag_s=MAX_LAG_S,
            n=300, random_state=RNG_SEED + k,
        )
        ax.fill_between(lags_s, lo, hi, color="gray", alpha=0.3, label="95% null")
        ax.plot(lags_s, corr, color=colors[k], lw=1.2)
        ax.axvline(0, color="k", lw=0.5, ls="--")
        lag_star, corr_star = au.peak_lag(lags_s, corr)
        ax.axvline(lag_star, color="C3", lw=0.8, ls=":")
        ax.set_title(f"ensemble {k}, {mode_name}  "
                     f"(peak @ {lag_star:+.1f}s, r={corr_star:+.2f})",
                     fontsize=9)
        if col == 0:
            ax.set_ylabel(f"xcorr (ens {k})")
        if k == K - 1:
            ax.set_xlabel("lag (s); + = neural leads behavior")
        peak_table.append({
            "mode": mode_name, "ensemble": k,
            "peak_lag_s": lag_star, "peak_corr": corr_star,
        })
fig.suptitle("Lagged cross-correlation (ensemble vs P(roam))")
fig.tight_layout()
save(fig, "08_lagged_xcorr.png")
plt.close(fig)
peak_xcorr_df = pd.DataFrame(peak_table)
print(peak_xcorr_df)


# %% Cell 11 — Lagged mutual information
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
mi_peaks = []
neural_argmax = np.argmax(cmeans, axis=1)
for col, (mode_name, st) in enumerate(
    [("fixed", states_fix), ("refit", states_ref)]
):
    lags_s, mi = au.lagged_mi(
        neural_argmax, st.astype(int), dt=ds.dt, max_lag_s=MAX_LAG_S
    )
    ax = axes[col]
    ax.plot(lags_s, mi, color="C3")
    ax.axvline(0, color="k", lw=0.5, ls="--")
    lag_star, mi_star = au.peak_lag(lags_s, mi)
    ax.axvline(lag_star, color="C0", lw=0.8, ls=":")
    ax.set_title(f"{mode_name}  (peak @ {lag_star:+.1f}s, MI={mi_star:.3f})")
    ax.set_xlabel("lag (s); + = neural leads behavior")
    if col == 0:
        ax.set_ylabel("MI (argmax ensemble, beh state)")
    mi_peaks.append({"mode": mode_name, "peak_lag_s": lag_star, "peak_MI": mi_star})
fig.suptitle("Lagged mutual information (discrete neural-argmax vs roam/dwell)")
fig.tight_layout()
save(fig, "09_lagged_mi.png")
plt.close(fig)


# %% Cell 12 — Peri-transition averages
trans = au.detect_transitions(states_fix, dt=ds.dt, refractory_s=2.0)
print(f"transitions: r->d = {len(trans['roam_to_dwell'])}, "
      f"d->r = {len(trans['dwell_to_roam'])}")

fig, axes = plt.subplots(K, 2, figsize=(9, 2.2 * K), sharex=True, sharey=True)
for col, (key, label) in enumerate(
    [("roam_to_dwell", "roam → dwell"), ("dwell_to_roam", "dwell → roam")]
):
    for k in range(K):
        ax = axes[k, col]
        M, time_axis = au.peri_event_matrix(
            cmeans[:, k], trans[key], dt=ds.dt, pre_s=10.0, post_s=10.0
        )
        if M.size and not np.all(np.isnan(M)):
            mean, lo, hi = au.peri_event_mean_ci(M)
            ax.plot(time_axis, mean, color=colors[k], lw=1.2)
            ax.fill_between(time_axis, lo, hi, color=colors[k], alpha=0.25)
        ax.axvline(0, color="k", lw=0.6, ls="--")
        ax.axhline(0, color="gray", lw=0.4, ls=":")
        if col == 0:
            ax.set_ylabel(f"ens {k}\nmean z-F")
        if k == K - 1:
            ax.set_xlabel("time from transition (s)")
        if k == 0:
            ax.set_title(label)
fig.suptitle(f"Peri-transition ensemble activity (n events shown above)")
fig.tight_layout()
save(fig, "10_peri_transition.png")
plt.close(fig)


# %% Cell 13 — Alt model: neural HMM vs behavioral state
n_states_neural = 2
neural_states, neural_post = au.fit_neural_hmm(
    ds.traces, n_states=n_states_neural, n_pcs=10, random_state=RNG_SEED
)

# Compute lagged kappa between Hungarian-aligned neural states and behavioral
# states. Hungarian alignment is recomputed at each lag (so that the lag
# estimate is not biased by a single choice of label mapping).
def lagged_kappa(a, b, dt, max_lag_s):
    a = np.asarray(a).astype(int)
    b = np.asarray(b).astype(int)
    N = len(a)
    max_lag = int(round(max_lag_s / dt))
    lags = np.arange(-max_lag, max_lag + 1)
    ks = np.zeros_like(lags, dtype=float)
    for i, k in enumerate(lags):
        if k >= 0:
            a_s = a[: N - k]
            b_s = b[k:]
        else:
            a_s = a[-k:]
            b_s = b[: N + k]
        ks[i] = au.cohen_kappa_aligned(a_s, b_s)
    return lags * dt, ks

lags_s, kappa_curve = lagged_kappa(
    neural_states, states_fix.astype(int) - 1, dt=ds.dt, max_lag_s=MAX_LAG_S
)
lag_star, kappa_star = au.peak_lag(lags_s, kappa_curve)
print(f"neural-HMM ↔ behavior(fixed) Hungarian kappa peak: "
      f"{kappa_star:.3f} at {lag_star:+.1f} s")

fig = plt.figure(figsize=(10, 5), constrained_layout=True)
gs = fig.add_gridspec(2, 1, height_ratios=[1, 2], hspace=0.4)
ax0 = fig.add_subplot(gs[0])
ax1 = fig.add_subplot(gs[1])
# state-bar comparison
for i in range(len(neural_states) - 1):
    color = "#4daf4a" if neural_states[i] == 0 else "#984ea3"
    ax0.axvspan(t_min[i], t_min[i + 1], ymin=0.5, ymax=1.0, color=color)
for i in range(len(states_fix) - 1):
    color = "#cc5500" if states_fix[i] == 1 else "#1a1aff"
    ax0.axvspan(t_min[i], t_min[i + 1], ymin=0.0, ymax=0.5, color=color)
ax0.set_yticks([0.25, 0.75])
ax0.set_yticklabels(["behavior\n(fixed HMM)", "neural HMM"])
ax0.set_xlim(t_min[0], t_min[-1])
ax0.set_xlabel("time (min)")
ax0.set_title("Discrete state sequences over time")
# lagged kappa
ax1.plot(lags_s, kappa_curve, color="C3")
ax1.axvline(0, color="k", lw=0.5, ls="--")
ax1.axvline(lag_star, color="C0", lw=0.8, ls=":")
ax1.set_xlabel("lag (s); + = neural leads behavior")
ax1.set_ylabel("Hungarian kappa")
ax1.set_title(f"peak kappa = {kappa_star:.3f} at {lag_star:+.1f} s")
fig.suptitle("Alt model: neural HMM ↔ behavioral roam/dwell")
save(fig, "11_neural_hmm_alignment.png")
plt.close(fig)


# %% Cell 14 — Verification
print("\n=== VERIFICATION ===")
# (1) dt × T duration
duration_ok = abs((ds.dt * ds.T) / 60 - 8.0) / 8.0 < 0.05
print(f"  (1) duration ≈ 8 min: {duration_ok}  ({ds.dt * ds.T:.1f} s)")
# (2) roam fraction matches existing notebook (~0.80)
print(f"  (2) fixed-HMM roam fraction = {roam_frac_fix:.3f} "
      f"(prior notebook expects ~0.80)")
# (3) cluster stability seed 0 vs seed 1
labels_b = au.cluster_neurons(ds.traces, K=K, random_state=1)
cmeans_b = au.cluster_mean_traces(ds.traces, labels_b)
# Hungarian-align columns of cmeans_b to cmeans
corr_mat = np.zeros((K, K))
for i in range(K):
    for j in range(K):
        corr_mat[i, j] = np.corrcoef(cmeans[:, i], cmeans_b[:, j])[0, 1]
row_ind, col_ind = au.linear_sum_assignment(-corr_mat)
matched_corrs = np.array([corr_mat[i, j] for i, j in zip(row_ind, col_ind)])
print(f"  (3) cluster stability (per-cluster corr seed 0 vs 1, aligned): "
      f"{matched_corrs}")
print(f"      min = {matched_corrs.min():.3f} (target > 0.95)")
# (4) self xcorr peaks at 0
ls, c = au.lagged_xcorr(cmeans[:, 0], cmeans[:, 0], dt=ds.dt, max_lag_s=MAX_LAG_S)
lag_self, c_self = au.peak_lag(ls, c)
print(f"  (4) self-xcorr peak: lag={lag_self:+.2f}s, corr={c_self:.3f} "
      f"(targets: 0.0, 1.0)")
# (5) sign-flip test
ls, c_neg = au.lagged_xcorr(-cmeans[:, 0], cmeans[:, 1],
                            dt=ds.dt, max_lag_s=MAX_LAG_S)
ls, c_pos = au.lagged_xcorr(cmeans[:, 0], cmeans[:, 1],
                            dt=ds.dt, max_lag_s=MAX_LAG_S)
lag_pos, _ = au.peak_lag(ls, c_pos)
lag_neg, _ = au.peak_lag(ls, c_neg)
print(f"  (5) sign-flip: original peak @ {lag_pos:+.1f}s, "
      f"negated peak @ {lag_neg:+.1f}s")
# (6) transition count vs state-boundary count
n_trans = len(trans["roam_to_dwell"]) + len(trans["dwell_to_roam"])
n_bound = int(np.sum(np.diff(states_fix) != 0))
print(f"  (6) transitions={n_trans}, raw boundaries={n_bound} (transitions ≤ raw)")
# (7) peri-event NaN-pad sanity
M0, _ = au.peri_event_matrix(cmeans[:, 0], np.array([0, ds.T - 1]),
                             dt=ds.dt, pre_s=10.0, post_s=10.0)
print(f"  (7) peri-event near edges has NaNs: "
      f"{np.isnan(M0).any()} (expected True)")


# %% Cell 15 — Summary CSV
summary_rows = []
for row in peak_table:
    summary_rows.append(
        {**row, "metric": "lagged_xcorr_peak_corr"}
    )
for row in mi_peaks:
    summary_rows.append(
        {"mode": row["mode"], "ensemble": -1,
         "peak_lag_s": row["peak_lag_s"], "peak_corr": row["peak_MI"],
         "metric": "lagged_MI_peak"}
    )
summary_rows.append(
    {"mode": "neural_hmm_vs_fixed", "ensemble": -1,
     "peak_lag_s": lag_star, "peak_corr": kappa_star,
     "metric": "lagged_Hungarian_kappa_peak"}
)
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT_DIR / "12_summary.csv", index=False)
print("\n=== SUMMARY ===")
print(summary_df.to_string(index=False))
print(f"\nAll outputs in {OUT_DIR}")
