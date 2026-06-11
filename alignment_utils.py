"""
Helpers for testing whether neural ensemble activity tracks roam/dwell
behavioral state in whole-brain C. elegans imaging, including time-lagged
analyses.

Future: an SLDS / switching-dynamical-system model (e.g. via the `ssm`
library) is the planned alternative when the HMM proves insufficient. Not
implemented in this version.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from hmmlearn.hmm import CategoricalHMM, GaussianHMM
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import cohen_kappa_score, mutual_info_score


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    traces: np.ndarray         # (T, N), z-scored fluorescence
    velocity: np.ndarray       # (T,), mm/s, signed
    ang_vel: np.ndarray        # (T,), rad/s, signed
    t: np.ndarray              # (T,), seconds since recording start
    dt: float                  # median sample interval, seconds

    @property
    def T(self) -> int:
        return self.traces.shape[0]

    @property
    def N(self) -> int:
        return self.traces.shape[1]

    @property
    def duration_s(self) -> float:
        return float(self.t[-1] - self.t[0])


def load_dataset(h5_path: str | Path) -> Dataset:
    with h5py.File(h5_path, "r") as f:
        traces = f["gcamp/trace_array"][...].astype(float)
        velocity = f["behavior/velocity"][...].astype(float)
        ang_vel = f["behavior/angular_velocity"][...].astype(float)
        ts = f["timing/timestamp_confocal"][...].astype(float)

    t = ts - ts[0]
    dt = float(np.median(np.diff(t)))
    return Dataset(traces=traces, velocity=velocity, ang_vel=ang_vel, t=t, dt=dt)


# ---------------------------------------------------------------------------
# Neural ensembles
# ---------------------------------------------------------------------------

def cluster_neurons(traces: np.ndarray, K: int = 3, random_state: int = 0) -> np.ndarray:
    """K-means on (N, T). Returns labels of shape (N,) in [0, K)."""
    km = KMeans(n_clusters=K, random_state=random_state, n_init=10)
    labels = km.fit_predict(traces.T)
    return labels


def cluster_mean_traces(traces: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-ensemble mean z-scored fluorescence. Returns (T, K)."""
    K = int(labels.max()) + 1
    return np.stack([traces[:, labels == k].mean(axis=1) for k in range(K)], axis=1)


def validate_cluster_count(
    traces: np.ndarray,
    Ks: range = range(2, 7),
    n_seeds: int = 5,
) -> dict:
    """Silhouette + WCSS elbow + ARI stability across seeds.

    Operates on neurons (rows of traces.T) using correlation distance.
    """
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    X = traces.T  # (N, T)
    # correlation distance is 1 - corr — but sklearn silhouette wants either
    # raw features (euclidean) or a precomputed distance matrix.
    corr = np.corrcoef(X)
    corr = np.clip(corr, -1.0, 1.0)
    D = 1.0 - corr
    np.fill_diagonal(D, 0.0)

    out = {"K": [], "wcss": [], "silhouette": [], "ari_stability": []}
    base_labels_by_K: dict[int, np.ndarray] = {}
    for K in Ks:
        km = KMeans(n_clusters=K, random_state=0, n_init=10)
        labels = km.fit_predict(X)
        base_labels_by_K[K] = labels
        out["K"].append(K)
        out["wcss"].append(float(km.inertia_))
        if K >= 2 and len(np.unique(labels)) > 1:
            out["silhouette"].append(
                float(silhouette_score(D, labels, metric="precomputed"))
            )
        else:
            out["silhouette"].append(np.nan)

        # stability via ARI vs other seeds
        aris = []
        for seed in range(1, n_seeds + 1):
            l2 = KMeans(n_clusters=K, random_state=seed, n_init=10).fit_predict(X)
            aris.append(adjusted_rand_score(labels, l2))
        out["ari_stability"].append(float(np.mean(aris)))

    out["labels_by_K"] = base_labels_by_K
    return out


# ---------------------------------------------------------------------------
# Behavioral HMM — both modes
# ---------------------------------------------------------------------------

# Hardcoded parameters from existing pipeline.
FIXED_SETPOINT = 450.0   # default; can be overridden via fit_behavior_hmm_fixed
FIXED_INTERCEPT = 0.0075
FIXED_TR = np.array([[0.9412, 0.0588], [0.0168, 0.9832]])
FIXED_EM = np.array([[0.9037, 0.0963], [0.0196, 0.9804]])


def _categorical_obs(
    speed_mms: np.ndarray,
    angspeed_deg: np.ndarray,
    set_point: float = FIXED_SETPOINT,
    intercept: float = FIXED_INTERCEPT,
) -> np.ndarray:
    """Threshold |speed| vs |ang_speed| into roam(1) / dwell(2) categorical obs."""
    obs = np.where(speed_mms > (angspeed_deg / set_point) + intercept, 1, 2)
    return obs


def fit_behavior_hmm_fixed(
    velocity: np.ndarray,
    ang_vel: np.ndarray,
    set_point: float = FIXED_SETPOINT,
    intercept: float = FIXED_INTERCEPT,
) -> tuple[np.ndarray, np.ndarray]:
    """Existing categorical HMM with hardcoded matrices.

    Returns
    -------
    states : (T,) in {1, 2}, Viterbi (1=roam, 2=dwell).
    post_roam : (T,) in [0, 1], posterior P(state=roam | obs).
    """
    speed = np.abs(velocity)
    angspeed = np.degrees(np.abs(ang_vel))
    obs = _categorical_obs(speed, angspeed, set_point, intercept).astype(int) - 1
    obs2d = obs.reshape(-1, 1)

    model = CategoricalHMM(n_components=2, init_params="", params="")
    model.startprob_ = np.array([0.5, 0.5])
    model.transmat_ = FIXED_TR
    model.emissionprob_ = FIXED_EM

    viterbi = model.predict(obs2d) + 1               # back to {1, 2}
    post = model.predict_proba(obs2d)                # (T, 2)
    post_roam = post[:, 0]
    return viterbi.astype(float), post_roam


def fit_behavior_hmm_refit(
    velocity: np.ndarray, ang_vel: np.ndarray, random_state: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Per-animal 2-state Gaussian HMM on (|speed|, |ang_speed|).

    State labeled `roam` by higher mean |speed|.
    """
    X = np.column_stack(
        [np.abs(velocity), np.degrees(np.abs(ang_vel))]
    )
    model = GaussianHMM(
        n_components=2,
        covariance_type="full",
        n_iter=200,
        tol=1e-4,
        random_state=random_state,
    )
    model.fit(X)
    viterbi = model.predict(X)                       # {0, 1}
    post = model.predict_proba(X)                    # (T, 2)

    # label state with higher mean |speed| as roam
    means_speed = model.means_[:, 0]
    roam_state = int(np.argmax(means_speed))
    states = np.where(viterbi == roam_state, 1, 2).astype(float)
    post_roam = post[:, roam_state]
    return states, post_roam


# ---------------------------------------------------------------------------
# Zero-lag alignment metrics
# ---------------------------------------------------------------------------

def pearson_cluster_vs_posterior(
    cluster_means: np.ndarray, post_roam: np.ndarray
) -> np.ndarray:
    """Returns (K,) Pearson correlations."""
    return np.array(
        [np.corrcoef(cluster_means[:, k], post_roam)[0, 1]
         for k in range(cluster_means.shape[1])]
    )


def hungarian_relabel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Relabel `a` so that its labels best match those of `b` (max overlap)."""
    a = np.asarray(a).astype(int)
    b = np.asarray(b).astype(int)
    labs_a = np.unique(a)
    labs_b = np.unique(b)
    M = np.zeros((len(labs_a), len(labs_b)))
    for i, la in enumerate(labs_a):
        for j, lb in enumerate(labs_b):
            M[i, j] = np.sum((a == la) & (b == lb))
    row_ind, col_ind = linear_sum_assignment(-M)
    mapping = {labs_a[i]: labs_b[j] for i, j in zip(row_ind, col_ind)}
    # any unmapped a-labels keep themselves
    out = a.copy()
    for la, lb in mapping.items():
        out[a == la] = lb
    return out


def mutual_info_argmax_vs_state(
    neural_argmax: np.ndarray, beh_state: np.ndarray
) -> float:
    return float(mutual_info_score(neural_argmax, beh_state))


def cohen_kappa_aligned(
    neural_argmax: np.ndarray, beh_state: np.ndarray
) -> float:
    relabeled = hungarian_relabel(neural_argmax, beh_state)
    return float(cohen_kappa_score(relabeled, beh_state))


# ---------------------------------------------------------------------------
# Lagged analysis
# ---------------------------------------------------------------------------

def _detrend_zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.nanmean(x)
    sd = np.nanstd(x)
    return x / sd if sd > 0 else x


def lagged_xcorr(
    x: np.ndarray, y: np.ndarray, dt: float, max_lag_s: float = 30.0
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-correlation as a function of lag.

    Convention: positive lag = x leads y. corr[k] = corr(x[t], y[t + k]) for
    integer-frame lag k. Biased normalization (sum / N) keeps the curve
    stable at long lags.
    """
    x = _detrend_zscore(x)
    y = _detrend_zscore(y)
    N = len(x)
    max_lag = int(round(max_lag_s / dt))
    lags = np.arange(-max_lag, max_lag + 1)
    corr = np.zeros_like(lags, dtype=float)
    for i, k in enumerate(lags):
        if k >= 0:
            corr[i] = np.sum(x[: N - k] * y[k:]) / N
        else:
            corr[i] = np.sum(x[-k:] * y[: N + k]) / N
    return lags * dt, corr


def lagged_mi(
    x_disc: np.ndarray, y_disc: np.ndarray, dt: float, max_lag_s: float = 30.0
) -> tuple[np.ndarray, np.ndarray]:
    """Mutual information vs lag for discrete signals.

    Convention: positive lag = x leads y.
    """
    x = np.asarray(x_disc).astype(int)
    y = np.asarray(y_disc).astype(int)
    N = len(x)
    max_lag = int(round(max_lag_s / dt))
    lags = np.arange(-max_lag, max_lag + 1)
    mi = np.zeros_like(lags, dtype=float)
    for i, k in enumerate(lags):
        if k >= 0:
            mi[i] = mutual_info_score(x[: N - k], y[k:])
        else:
            mi[i] = mutual_info_score(x[-k:], y[: N + k])
    return lags * dt, mi


def peak_lag(lags_s: np.ndarray, curve: np.ndarray) -> tuple[float, float]:
    """Return (lag_at_peak_in_seconds, peak_value)."""
    idx = int(np.argmax(np.abs(curve)))
    return float(lags_s[idx]), float(curve[idx])


# ---------------------------------------------------------------------------
# Peri-transition
# ---------------------------------------------------------------------------

def detect_transitions(
    beh_states: np.ndarray, dt: float, refractory_s: float = 2.0
) -> dict[str, np.ndarray]:
    """Detect 1->2 and 2->1 transitions; reject any within `refractory_s` of another."""
    states = np.asarray(beh_states)
    diffs = np.diff(states)
    r2d = np.where(diffs > 0)[0] + 1   # index of first dwell frame
    d2r = np.where(diffs < 0)[0] + 1   # index of first roam frame
    refrac = int(round(refractory_s / dt))

    def apply_refractory(idxs: np.ndarray) -> np.ndarray:
        if len(idxs) == 0:
            return idxs
        keep = [idxs[0]]
        for i in idxs[1:]:
            if i - keep[-1] >= refrac:
                keep.append(i)
        return np.array(keep)

    return {
        "roam_to_dwell": apply_refractory(r2d),
        "dwell_to_roam": apply_refractory(d2r),
    }


def peri_event_matrix(
    signal: np.ndarray,
    event_idxs: np.ndarray,
    dt: float,
    pre_s: float = 10.0,
    post_s: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (M, time_axis) where M has shape (n_events, window_len).

    Out-of-bounds samples are NaN-padded.
    """
    pre = int(round(pre_s / dt))
    post = int(round(post_s / dt))
    win = pre + post + 1
    time_axis = (np.arange(win) - pre) * dt
    N = len(signal)
    M = np.full((len(event_idxs), win), np.nan)
    for r, ev in enumerate(event_idxs):
        a = ev - pre
        b = ev + post + 1
        src_a = max(a, 0)
        src_b = min(b, N)
        dst_a = src_a - a
        dst_b = dst_a + (src_b - src_a)
        M[r, dst_a:dst_b] = signal[src_a:src_b]
    return M, time_axis


def peri_event_mean_ci(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean ± 95% CI (normal approx) across events, ignoring NaNs."""
    mean = np.nanmean(M, axis=0)
    se = np.nanstd(M, axis=0) / np.sqrt(np.sum(~np.isnan(M), axis=0))
    return mean, mean - 1.96 * se, mean + 1.96 * se


# ---------------------------------------------------------------------------
# Neural HMM (alt model)
# ---------------------------------------------------------------------------

def fit_neural_hmm(
    traces: np.ndarray,
    n_states: int = 2,
    n_pcs: int = 10,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """PCA → GaussianHMM on neural data.

    Returns Viterbi states in {0, ..., n_states - 1} and posterior (T, n_states).
    """
    pca = PCA(n_components=n_pcs, random_state=random_state)
    Z = pca.fit_transform(traces)
    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=200,
        tol=1e-4,
        random_state=random_state,
    )
    model.fit(Z)
    states = model.predict(Z)
    post = model.predict_proba(Z)
    return states, post


# ---------------------------------------------------------------------------
# Circular-shift null distribution
# ---------------------------------------------------------------------------

def circshift_null_xcorr(
    x: np.ndarray,
    y: np.ndarray,
    dt: float,
    max_lag_s: float = 30.0,
    n: int = 500,
    min_shift_s: float = 5.0,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-lag null envelope for lagged_xcorr via circular shifts of y.

    Returns
    -------
    lags_s, lo_95, hi_95 : per-lag 2.5 / 97.5 percentile under the null.
    """
    rng = np.random.default_rng(random_state)
    N = len(y)
    min_shift = int(round(min_shift_s / dt))
    nulls = []
    for _ in range(n):
        s = rng.integers(min_shift, N - min_shift)
        y_shift = np.roll(y, s)
        lags_s, c = lagged_xcorr(x, y_shift, dt=dt, max_lag_s=max_lag_s)
        nulls.append(c)
    nulls = np.stack(nulls, axis=0)
    lo = np.percentile(nulls, 2.5, axis=0)
    hi = np.percentile(nulls, 97.5, axis=0)
    return lags_s, lo, hi
