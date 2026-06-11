"""
Behavioral feature library for predicting neural state.

Builds a ~200-feature panel from the raw behavior streams in the HDF5 file
plus body-angle PCA, smoothing, derivatives, time-lagged versions, and a few
hand-picked composites motivated by the roam/dwell convention
(roam = high velocity, low turning; dwell = low velocity, high turning).
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from alignment_utils import Dataset

EPS = 1e-9


# ---------------------------------------------------------------------------
# primitive transforms
# ---------------------------------------------------------------------------

def rolling_mean(x: np.ndarray, w_frames: int) -> np.ndarray:
    """Centered rolling mean. Edge values use the available subwindow."""
    if w_frames <= 1:
        return x.astype(float).copy()
    return (
        pd.Series(x)
        .rolling(window=w_frames, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )


def central_diff(x: np.ndarray, dt: float) -> np.ndarray:
    """Central difference / dt; endpoints NaN."""
    out = np.full_like(x, np.nan, dtype=float)
    if len(x) >= 3:
        out[1:-1] = (x[2:] - x[:-2]) / (2.0 * dt)
    return out


def time_lag(x: np.ndarray, lag_frames: int) -> np.ndarray:
    """Return y where y[t] = x[t + lag_frames]; NaN-pad where out-of-range.

    Positive lag pulls FUTURE values to the current timestep (so positive lag
    in a feature tests whether the future of behavior predicts the present
    neural state — equivalent to "neural state precedes behavior").
    """
    n = len(x)
    out = np.full(n, np.nan, dtype=float)
    if lag_frames == 0:
        out[:] = x
    elif lag_frames > 0:
        if lag_frames < n:
            out[: n - lag_frames] = x[lag_frames:]
    else:  # lag_frames < 0
        k = -lag_frames
        if k < n:
            out[k:] = x[: n - k]
    return out


# ---------------------------------------------------------------------------
# extra fields from the HDF5 file (not already in Dataset)
# ---------------------------------------------------------------------------

def load_extra_fields(h5_path: str | Path) -> dict[str, np.ndarray]:
    extras = {}
    with h5py.File(h5_path, "r") as f:
        extras["worm_curvature"] = f["behavior/worm_curvature"][...].astype(float)
        extras["head_angle"] = f["behavior/head_angle"][...].astype(float)
        extras["worm_angle"] = f["behavior/worm_angle"][...].astype(float)
        extras["reversal_vec"] = f["behavior/reversal_vec"][...].astype(float)
        extras["x_pos"] = f["behavior/zeroed_x_confocal"][...].astype(float)
        extras["y_pos"] = f["behavior/zeroed_y_confocal"][...].astype(float)
        extras["body_angle"] = f["behavior/body_angle"][...].astype(float)  # (T, 30)
    return extras


# ---------------------------------------------------------------------------
# main builder
# ---------------------------------------------------------------------------

WINDOWS_S = (1.0, 2.0, 5.0, 10.0, 30.0)
LAGS_S = (-20.0, -10.0, -5.0, 5.0, 10.0, 20.0)


def build_feature_library(
    ds: Dataset, h5_path: str | Path, random_state: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the (T x F) feature matrix.

    Returns
    -------
    features : DataFrame indexed by frame, columns named for each feature.
    summary : DataFrame, one row per feature with stats (min/max/mean/std/nans).
    """
    extras = load_extra_fields(h5_path)
    dt = ds.dt
    T = ds.T
    frames_for_s = lambda s: max(1, int(round(s / dt)))  # noqa: E731

    feats: dict[str, np.ndarray] = {}

    # ---- base signals (12) -----------------------------------------------
    v = ds.velocity.astype(float)
    av = np.abs(v)
    w = np.degrees(ds.ang_vel.astype(float))  # to deg/s
    aw = np.abs(w)
    curv = extras["worm_curvature"]
    ha = extras["head_angle"]
    aha = np.abs(ha)
    swa = np.sin(extras["worm_angle"])
    cwa = np.cos(extras["worm_angle"])
    rev = extras["reversal_vec"]
    xp = extras["x_pos"]
    yp = extras["y_pos"]
    dxp = central_diff(xp, dt)
    dyp = central_diff(yp, dt)
    xy_speed = np.sqrt(dxp ** 2 + dyp ** 2)

    # body-angle PCA / summaries
    body = extras["body_angle"]  # (T, 30)
    pca = PCA(n_components=1, random_state=random_state)
    body_pc1 = pca.fit_transform(body)[:, 0]
    body_rms = np.sqrt(np.mean(body ** 2, axis=1))
    body_std = np.std(body, axis=1)

    base: dict[str, np.ndarray] = {
        "velocity": v,
        "abs_velocity": av,
        "ang_vel_deg": w,
        "abs_ang_vel_deg": aw,
        "worm_curvature": curv,
        "head_angle": ha,
        "abs_head_angle": aha,
        "sin_worm_angle": swa,
        "cos_worm_angle": cwa,
        "reversal_vec": rev,
        "xy_speed": xy_speed,
        "body_pc1": body_pc1,
        "body_rms": body_rms,
        "body_std": body_std,
    }
    feats.update(base)

    # ---- smoothed versions ----------------------------------------------
    for name, x in base.items():
        for W in WINDOWS_S:
            feats[f"{name}__smW{int(W)}s"] = rolling_mean(x, frames_for_s(W))

    # ---- derivatives of smoothed signals (signed and abs) ---------------
    deriv_targets = [
        "velocity", "ang_vel_deg", "worm_curvature", "head_angle",
        "sin_worm_angle", "cos_worm_angle", "body_pc1", "body_rms",
        "xy_speed",
    ]
    for name in deriv_targets:
        for W in WINDOWS_S:
            smoothed = feats[f"{name}__smW{int(W)}s"]
            d = central_diff(smoothed, dt)
            feats[f"d_{name}__smW{int(W)}s"] = d
            feats[f"abs_d_{name}__smW{int(W)}s"] = np.abs(d)

    # ---- lagged versions of curated subset ------------------------------
    lag_targets = [
        "abs_velocity",
        "abs_ang_vel_deg",
        "worm_curvature",
        "abs_velocity__smW5s",
        "abs_ang_vel_deg__smW5s",
        "worm_curvature__smW5s",
        "abs_d_velocity__smW5s",
        "abs_d_ang_vel_deg__smW5s",
        "body_pc1__smW5s",
        "xy_speed__smW5s",
    ]
    for name in lag_targets:
        x = feats[name]
        for L in LAGS_S:
            sign = "+" if L > 0 else "-"
            feats[f"{name}__lag{sign}{int(abs(L))}s"] = time_lag(
                x, int(round(L / dt))
            )

    # ---- composites -----------------------------------------------------
    for k in (50, 150, 250, 450, 1000):
        feats[f"absv_minus_absw_over_{k}"] = av - aw / k

    feats["absv_over_absw_plus_eps"] = av / (aw + EPS)
    # Use unitless rescaling so atan2 isn't dominated by one axis.
    aw_norm = aw / (np.std(aw) + EPS)
    av_norm = av / (np.std(av) + EPS)
    feats["atan2_aw_av"] = np.arctan2(aw_norm, av_norm)

    # turn-rate-in-window: rolling count of frames with |ang_vel| > 75th %ile
    aw_threshold = np.percentile(aw, 75)
    aw_above = (aw > aw_threshold).astype(float)
    for W in (2.0, 5.0, 10.0, 30.0):
        wf = frames_for_s(W)
        feats[f"turn_rate_in_{int(W)}s"] = (
            pd.Series(aw_above)
            .rolling(window=wf, center=True, min_periods=1)
            .sum()
            .to_numpy()
        ) / wf

    # rolling fraction of time spent reversing
    for W in (2.0, 5.0, 10.0, 30.0):
        wf = frames_for_s(W)
        feats[f"reversal_frac_in_{int(W)}s"] = (
            pd.Series(rev)
            .rolling(window=wf, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )

    # rolling std of velocity (a "is the worm moving consistently?" proxy)
    for W in (5.0, 10.0, 30.0):
        feats[f"velocity_std_in_{int(W)}s"] = (
            pd.Series(v)
            .rolling(window=frames_for_s(W), center=True, min_periods=1)
            .std()
            .to_numpy()
        )

    df = pd.DataFrame(feats)
    assert len(df) == T, f"feature length mismatch: {len(df)} vs {T}"

    summary = pd.DataFrame({
        "feature": df.columns,
        "n_nan": df.isna().sum().values,
        "min": df.min(skipna=True).values,
        "max": df.max(skipna=True).values,
        "mean": df.mean(skipna=True).values,
        "std": df.std(skipna=True).values,
    })
    return df, summary
