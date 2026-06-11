"""
Shared helpers for the NeuroPAL identity analysis subproject.

Indexing convention (verified against the lab's ANTSUN_09-25-07.ipynb notebook):

    - labels.csv has 240 rows; column 'ROI ID' is the **1-indexed** catalog
      position.
    - The H5 field /neuropal_registration/roi_match has length 240 and is
      indexed by the (1-indexed) catalog position too. Its VALUE at position
      `roi_id` is a 1-indexed Julia column index into the (n_neurons x time)
      trace array; value <= 0 means "not matched" (sentinel observed = 0).
    - Python's trace_array has shape (T, N). To get the trace of a neuron whose
      catalog ROI ID is `r`:
          v = roi_match[r - 1]              # Python 0-indexed access
          if v <= 0: unmatched
          else: trace = trace_array[:, v - 1]    # Julia 1-indexed value -> Python col
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

DATA_ROOT = Path(
    "/store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed"
)
UNMATCHED_SENTINEL = 0   # roi_match <= 0 means not matched


# ---------------------------------------------------------------------------
# Path discovery
# ---------------------------------------------------------------------------

def find_h5(code: str) -> Path | None:
    """Locate the data H5 for a dataset code, falling back to _output_original."""
    for suffix in ("_output", "_output_original"):
        h5 = DATA_ROOT / f"{code}{suffix}" / f"{code}-data.h5"
        if h5.exists():
            return h5
    return None


def find_labels_csv(code: str) -> Path | None:
    """Locate the labels.csv next to a dataset's H5 file."""
    for suffix in ("_output", "_output_original"):
        csv = DATA_ROOT / f"{code}{suffix}" / "neuropal_label" / "labels.csv"
        if csv.exists():
            return csv
    return None


def dataset_folder(code: str) -> Path | None:
    """Return whichever <code>_output*/ folder exists for this dataset."""
    h5 = find_h5(code)
    return h5.parent if h5 else None


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class NeuropalDataset:
    code: str
    traces: np.ndarray             # (T, N) z-scored
    raw_F_over_Fmean: np.ndarray   # (T, N) F/F_mean (not z-scored), for CV calc
    timestamps: np.ndarray         # (T,)
    dt: float
    roi_match: np.ndarray | None             # (240,) 1-indexed; 0 = unmatched. None if no neuropal.
    roi_match_confidence: np.ndarray | None  # (240,) registration confidence
    labels: pd.DataFrame | None              # 240 rows with neuron class metadata

    @property
    def T(self) -> int:
        return self.traces.shape[0]

    @property
    def N(self) -> int:
        return self.traces.shape[1]

    @property
    def has_neuropal(self) -> bool:
        return self.roi_match is not None and self.labels is not None


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_neuropal_dataset(code: str) -> NeuropalDataset:
    h5 = find_h5(code)
    if h5 is None:
        raise FileNotFoundError(f"No H5 found for {code}")
    csv = find_labels_csv(code)
    with h5py.File(h5, "r") as f:
        traces = f["gcamp/trace_array"][...].astype(float)
        if "gcamp/traces_array_F_Fmean" in f:
            raw_F = f["gcamp/traces_array_F_Fmean"][...].astype(float)
        else:
            raw_F = traces.copy()
        ts = f["timing/timestamp_confocal"][...].astype(float)
        if "neuropal_registration/roi_match" in f:
            roi_match = f["neuropal_registration/roi_match"][...].astype(int)
            roi_match_conf = (
                f["neuropal_registration/roi_match_confidence"][...].astype(float)
            )
        else:
            roi_match = None
            roi_match_conf = None
    if csv is not None:
        labels = pd.read_csv(csv)
    else:
        labels = None
    t = ts - ts[0]
    dt = float(np.median(np.diff(t)))
    return NeuropalDataset(
        code=code, traces=traces, raw_F_over_Fmean=raw_F,
        timestamps=t, dt=dt,
        roi_match=roi_match, roi_match_confidence=roi_match_conf,
        labels=labels,
    )


# ---------------------------------------------------------------------------
# Identity lookup
# ---------------------------------------------------------------------------

@dataclass
class LookupResult:
    neuron_class: str
    roi_id: int          # 1-indexed catalog position
    trace_col: int | None        # 0-indexed Python column; None if unmatched
    label_confidence: int        # 0..5 from labels.csv
    registration_confidence: float
    coordinates: tuple[float, float, float] | None
    alternatives: str
    notes: str
    trace: np.ndarray | None     # (T,)

    @property
    def matched(self) -> bool:
        return self.trace_col is not None


def _parse_coords(s) -> tuple[float, float, float] | None:
    if not isinstance(s, str):
        return None
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        return None
    try:
        return float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError:
        return None


def _lookup_by_roi_id(
    ds: NeuropalDataset, roi_id: int, row: pd.Series
) -> LookupResult:
    cat_idx = roi_id - 1
    v = int(ds.roi_match[cat_idx])
    if v <= UNMATCHED_SENTINEL:
        trace_col = None
        trace = None
    else:
        trace_col = v - 1
        trace = ds.traces[:, trace_col].copy()
    return LookupResult(
        neuron_class=row["Neuron Class"],
        roi_id=roi_id,
        trace_col=trace_col,
        label_confidence=int(row["Confidence"]),
        registration_confidence=float(ds.roi_match_confidence[cat_idx]),
        coordinates=_parse_coords(row.get("Coordinates")),
        alternatives=row.get("Alternatives", "") if isinstance(row.get("Alternatives"), str) else "",
        notes=row.get("Notes", "") if isinstance(row.get("Notes"), str) else "",
        trace=trace,
    )


def lookup_by_class(
    ds: NeuropalDataset, neuron_class: str,
    prefer_matched: bool = True,
) -> list[LookupResult]:
    """Find all label rows for a given neuron class. Returns a list because
    a class can appear multiple times (multiple ROI candidates). Sorted by
    (matched-first if prefer_matched, then by descending label_confidence)."""
    if not ds.has_neuropal:
        raise ValueError(f"{ds.code} has no neuropal registration")
    rows = ds.labels[ds.labels["Neuron Class"] == neuron_class]
    if len(rows) == 0:
        return []
    results = [_lookup_by_roi_id(ds, int(r["ROI ID"]), r) for _, r in rows.iterrows()]
    if prefer_matched:
        results.sort(key=lambda r: (not r.matched, -int(r.label_confidence)))
    return results


def lookup_by_roi_id(ds: NeuropalDataset, roi_id: int) -> LookupResult:
    if not ds.has_neuropal:
        raise ValueError(f"{ds.code} has no neuropal registration")
    rows = ds.labels[ds.labels["ROI ID"] == roi_id]
    if len(rows) == 0:
        raise KeyError(f"No labels.csv entry for ROI ID {roi_id}")
    return _lookup_by_roi_id(ds, int(roi_id), rows.iloc[0])


def matched_named_neurons(ds: NeuropalDataset) -> pd.DataFrame:
    """Return a DataFrame of all labeled (Neuron Class != 'UNKNOWN') and matched
    (roi_match > 0) entries in this dataset.

    Columns: neuron_class, roi_id, trace_col, label_confidence,
             registration_confidence, x, y, z.
    """
    if not ds.has_neuropal:
        return pd.DataFrame()
    rows = []
    for _, row in ds.labels.iterrows():
        roi_id = int(row["ROI ID"])
        if row["Neuron Class"] == "UNKNOWN":
            continue
        v = int(ds.roi_match[roi_id - 1])
        if v <= UNMATCHED_SENTINEL:
            continue
        coords = _parse_coords(row.get("Coordinates"))
        rows.append({
            "neuron_class": row["Neuron Class"],
            "roi_id": roi_id,
            "trace_col": v - 1,
            "label_confidence": int(row["Confidence"]),
            "registration_confidence": float(ds.roi_match_confidence[roi_id - 1]),
            "x": coords[0] if coords else np.nan,
            "y": coords[1] if coords else np.nan,
            "z": coords[2] if coords else np.nan,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Multi-dataset listing
# ---------------------------------------------------------------------------

def list_all_dataset_codes() -> list[str]:
    """All *_output / *_output_original folders in data_processed, deduplicated
    by dataset code (skip *_output_bad and *rerunwoldpreprocessing*)."""
    codes = set()
    for p in DATA_ROOT.glob("*_output*"):
        if "_output_bad" in p.name:
            continue
        if "rerunwoldpreprocessing" in p.name:
            continue
        code = re.sub(r"_output(_original)?$", "", p.name)
        codes.add(code)
    return sorted(codes)
