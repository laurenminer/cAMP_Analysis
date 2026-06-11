"""
Task 1: plot the calcium trace of individual identified neurons in 2025-09-25-07,
to verify our roi_match -> trace_array indexing matches the lab's ANTSUN
notebook conventions.

Outputs (in neuropal_analysis/figures/ and /tables/):
  - tables/01_lookup_table.csv   one row per attempted neuron-class lookup
  - figures/01_single_neuron_<class>.png   one-trace-per-figure for each
  - figures/02_lab_reference_traces.png    stacked traces, all in one figure
"""

# %% Cell 1 — imports and config
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import neuropal_utils as nu

DATASET_CODE = "2025-09-25-07"
OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"

# A short reference set of well-known neurons commonly highlighted in lab plots.
# The lab notebook plots variants of these; we'll try all and report matches.
REFERENCE_NEURONS = [
    "AVAL", "AVAR",      # command interneurons (reversal)
    "AVEL", "AVER",      # premotor / backward
    "AVBL", "AVBR",      # forward locomotion
    "AVDL", "AVDR",      # backward locomotion
    "AIBL", "AIBR",      # interneurons, modulate state transitions
    "RIML", "RIMR",      # modulate motor program
    "RIS",               # quiescence
    "RID",               # forward modulation
    "AIYL", "AIYR",      # chemotaxis / state-related
    "RIBL", "RIBR",
    "I3",                # pharyngeal (just to verify a different system)
]


# %% Cell 2 — load and lookup
ds = nu.load_neuropal_dataset(DATASET_CODE)
print(f"Loaded {DATASET_CODE}: traces shape {ds.traces.shape}, "
      f"roi_match length {len(ds.roi_match) if ds.has_neuropal else 'N/A'}, "
      f"labels rows {len(ds.labels) if ds.has_neuropal else 'N/A'}")

t_min = ds.timestamps / 60.0

rows = []
for cls in REFERENCE_NEURONS:
    results = nu.lookup_by_class(ds, cls)
    if len(results) == 0:
        rows.append({
            "neuron_class": cls, "status": "not_in_labels_csv",
            "roi_id": None, "trace_col": None,
            "label_confidence": None, "registration_confidence": None,
        })
        continue
    # take the best matched candidate (if any), else the highest-confidence unmatched
    best = results[0]
    rows.append({
        "neuron_class": cls,
        "status": "matched" if best.matched else "unmatched",
        "roi_id": best.roi_id,
        "trace_col": best.trace_col,
        "label_confidence": best.label_confidence,
        "registration_confidence": round(best.registration_confidence, 5),
        "n_candidates": len(results),
    })

lookup_df = pd.DataFrame(rows)
lookup_df.to_csv(TBL_DIR / "01_lookup_table.csv", index=False)
print("\n=== lookup table ===")
print(lookup_df.to_string(index=False))


# %% Cell 3 — single-trace figures
plt.rcParams["figure.dpi"] = 120
matched = lookup_df[lookup_df["status"] == "matched"]
print(f"\nMatched: {len(matched)} of {len(REFERENCE_NEURONS)} reference neurons")

for _, row in matched.iterrows():
    cls = row["neuron_class"]
    col = int(row["trace_col"])
    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.plot(t_min, ds.traces[:, col], color="black", lw=0.8)
    ax.axhline(0, color="gray", lw=0.4, ls=":")
    ax.set_xlim(t_min[0], t_min[-1])
    ax.set_xlabel("time (min)")
    ax.set_ylabel("z-scored F")
    ax.set_title(
        f"{DATASET_CODE} — {cls}   "
        f"(ROI ID {int(row['roi_id'])}, trace col {col}, "
        f"label conf {int(row['label_confidence'])})"
    )
    fig.tight_layout()
    out = FIG_DIR / f"01_single_neuron_{cls}.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  saved {out.name}")


# %% Cell 4 — combined stacked figure (lab-style)
if len(matched) > 0:
    n = len(matched)
    fig, axes = plt.subplots(n, 1, figsize=(11, 1.1 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, matched.iterrows()):
        col = int(row["trace_col"])
        ax.plot(t_min, ds.traces[:, col], color="black", lw=0.7)
        ax.axhline(0, color="gray", lw=0.3, ls=":")
        ax.set_ylabel(f"{row['neuron_class']}\n(col {col})",
                      rotation=0, ha="right", va="center", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_ylim(np.percentile(ds.traces[:, col], 1) - 0.3,
                    np.percentile(ds.traces[:, col], 99) + 0.3)
    axes[-1].set_xlabel("time (min)")
    fig.suptitle(
        f"{DATASET_CODE} — reference identified neurons "
        f"(z-scored F, sourced from /gcamp/trace_array via roi_match)",
        fontsize=10,
    )
    fig.tight_layout()
    out = FIG_DIR / "02_lab_reference_traces.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"\nSaved combined figure: {out.name}")


# %% Cell 5 — self-consistency checks
print("\n=== self-consistency checks ===")
# (1) no two matched ROI IDs resolve to the same trace_col (collision check)
matched_cols = matched["trace_col"].dropna().astype(int).tolist()
print(f"  (1) collisions among matched trace_cols: "
      f"{len(matched_cols) - len(set(matched_cols))} "
      f"({len(matched_cols)} matched, {len(set(matched_cols))} unique cols)")
# Note: collisions are EXPECTED if two label rows both point to the same
# trace column (e.g. AVAR and AVAL both labeled as "AVAL" with different
# confidences) — this is benign provenance, not a bug.

# (2) every matched value is in valid trace-column range
m = lookup_df[lookup_df.status == "matched"]
if len(m) > 0:
    cols = m["trace_col"].astype(int)
    print(f"  (2) all matched trace_cols in [0, N=132): "
          f"{((cols >= 0) & (cols < ds.N)).all()}")
    # (3) trace variance non-zero
    var_ok = all(ds.traces[:, int(c)].std() > 0 for c in cols)
    print(f"  (3) all matched traces have non-zero variance: {var_ok}")

print(f"\nAll outputs in {OUT_DIR}/figures and {OUT_DIR}/tables")
