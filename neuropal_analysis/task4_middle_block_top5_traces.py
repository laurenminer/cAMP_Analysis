"""
Find the top-5 anchors in the cAMP "middle block" (premotor / locomotion
ensemble in the K=3 anchor heatmap) by experimental/GFP median CV fold change,
then plot a representative GFP trace next to a representative cAMP trace for
each.

"Representative" = the animal whose CV is closest to the MEAN CV of that
class across the recorded animals (separately for GFP and cAMP).

Reads (all already on disk):
  - tables/02_anchor_neurons.csv
  - tables/06_anchor_mannwhitney.csv
  - tables/05_gfp_cv_per_class.csv
  - tables/03_cv_per_neuron_per_animal.csv
  - tables/08_coclustering_frequency_k3.csv   (for cAMP ordering / blocks)
  - gfp_extracted/<code>/traces_array_F_Fmean.csv
  - gfp_extracted/<code>/roi_matches.csv
  - <gfp source>/<code>_output/neuropal_label/labels.csv
  - cAMP H5 via neuropal_utils

Writes:
  - figures/20_top5_middle_block_traces.png
  - tables/11_top5_middle_block_chosen_animals.csv
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import neuropal_utils as nu   # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"
GFP_DIR = OUT_DIR / "gfp_extracted"
GFP_SRC = Path("/storage/fs/store1/shared/panneuralGFP_new/data_processed")
SKIP_FRAMES = 5


# ---------------------------------------------------------------------------
# 1. Identify the middle block via hierarchical fcluster on the cAMP K=3 matrix
# ---------------------------------------------------------------------------
anchors = set(pd.read_csv(TBL_DIR / "02_anchor_neurons.csv")["neuron_class"])
camp = pd.read_csv(TBL_DIR / "08_coclustering_frequency_k3.csv")
camp_a = camp[camp.class_a.isin(anchors) & camp.class_b.isin(anchors)]
classes_all = sorted(set(camp_a.class_a) | set(camp_a.class_b))


def square(pairs_df, classes):
    M = np.full((len(classes), len(classes)), np.nan)
    idx = {c: i for i, c in enumerate(classes)}
    for _, r in pairs_df.iterrows():
        i, j = idx[r["class_a"]], idx[r["class_b"]]
        M[i, j] = r["co_freq"]; M[j, i] = r["co_freq"]
    np.fill_diagonal(M, 1.0)
    return M


M = square(camp_a, classes_all)
D = 1.0 - M
np.fill_diagonal(D, 0.0)
D = np.nan_to_num(D, nan=1.0)
D = (D + D.T) / 2
cond = squareform(D, checks=False)
Z = linkage(cond, method="average")
ordering = leaves_list(Z)
classes_ord = [classes_all[i] for i in ordering]

# Cut into 3 blocks
block_ids = fcluster(Z, t=3, criterion="maxclust")  # shape (n_classes,) original order
block_id_by_class = {c: int(b) for c, b in zip(classes_all, block_ids)}
# Determine which block is "middle" by looking at average ordering position
order_pos = {classes_ord[i]: i for i in range(len(classes_ord))}
avg_pos = {b: np.mean([order_pos[c] for c, bb in block_id_by_class.items() if bb == b])
           for b in set(block_ids)}
sorted_blocks = sorted(avg_pos.items(), key=lambda kv: kv[1])
middle_block_id = sorted_blocks[1][0]   # the block with mid-rank average position
middle_classes = [c for c, b in block_id_by_class.items() if b == middle_block_id]
print(f"Three blocks (sorted by average row position):")
for b, ap in sorted_blocks:
    size = sum(1 for v in block_id_by_class.values() if v == b)
    print(f"  block {b}: avg row {ap:.1f}, n_classes = {size}")
print(f"Middle block ({len(middle_classes)} classes): {sorted(middle_classes)}")


# ---------------------------------------------------------------------------
# 2. Top 5 by fold_change_median within the middle block
# ---------------------------------------------------------------------------
mw = pd.read_csv(TBL_DIR / "06_anchor_mannwhitney.csv")
mw_mid = mw[mw.neuron_class.isin(middle_classes)].copy()
mw_mid = mw_mid.dropna(subset=["fold_change_median"])
top5 = mw_mid.sort_values("fold_change_median", ascending=False).head(5)
print("\nTop 5 middle-block anchors by CV fold change:")
print(top5[["neuron_class", "n_exp", "n_gfp", "exp_median", "gfp_median",
            "fold_change_median", "p_value"]].to_string(index=False))


# ---------------------------------------------------------------------------
# 3. Representative-animal picker
# ---------------------------------------------------------------------------
gfp_per_class = pd.read_csv(TBL_DIR / "05_gfp_cv_per_class.csv")
exp_per_class = pd.read_csv(TBL_DIR / "03_cv_per_neuron_per_animal.csv")
exp_per_class = exp_per_class[exp_per_class.is_anchor]


def pick_rep_gfp(cls):
    sub = gfp_per_class[gfp_per_class.neuron_class == cls]
    if len(sub) == 0:
        return None
    target = float(sub["CV"].mean())
    i = (sub["CV"] - target).abs().idxmin()
    row = sub.loc[i]
    return {"dataset_code": row["dataset_code"],
            "CV": float(row["CV"]),
            "trace_col": int(row["trace_col"])}


def pick_rep_exp(cls):
    sub = exp_per_class[exp_per_class.neuron_class == cls]
    if len(sub) == 0:
        return None
    target = float(sub["CV"].mean())
    i = (sub["CV"] - target).abs().idxmin()
    row = sub.loc[i]
    return {"dataset_code": row["dataset_code"],
            "CV": float(row["CV"]),
            "trace_col": int(row["trace_col"])}


# ---------------------------------------------------------------------------
# 4. Trace loaders
# ---------------------------------------------------------------------------
def load_gfp_trace(code, trace_col):
    csv = GFP_DIR / code / "traces_array_F_Fmean.csv"
    # Julia row-major: shape (n_neurons, n_t)
    arr = pd.read_csv(csv, header=None).values
    if trace_col < 0 or trace_col >= arr.shape[0]:
        return None
    return arr[trace_col, :]


def load_camp_trace(code, trace_col):
    ds = nu.load_neuropal_dataset(code)
    F = ds.raw_F_over_Fmean   # (T, N)
    if trace_col < 0 or trace_col >= F.shape[1]:
        return None
    return F[:, trace_col]


# ---------------------------------------------------------------------------
# 5. Plot 5 rows x 2 cols
# ---------------------------------------------------------------------------
chosen_rows = []
fig, axes = plt.subplots(5, 2, figsize=(12, 9), sharey="row")
for i, (_, mw_row) in enumerate(top5.iterrows()):
    cls = mw_row["neuron_class"]
    rep_g = pick_rep_gfp(cls)
    rep_e = pick_rep_exp(cls)
    if rep_g is None or rep_e is None:
        print(f"  [{cls}] missing rep, skipping")
        continue
    g_trace = load_gfp_trace(rep_g["dataset_code"], rep_g["trace_col"])
    e_trace = load_camp_trace(rep_e["dataset_code"], rep_e["trace_col"])

    ax_g = axes[i, 0]; ax_e = axes[i, 1]
    if g_trace is not None:
        ax_g.plot(g_trace, color="#444444", lw=0.7)
    ax_g.set_title(f"GFP — {rep_g['dataset_code']}  (CV={rep_g['CV']:.2f})",
                   fontsize=9)
    if e_trace is not None:
        ax_e.plot(e_trace, color="C0", lw=0.7)
    ax_e.set_title(f"cAMP — {rep_e['dataset_code']}  (CV={rep_e['CV']:.2f})",
                   fontsize=9)
    ax_g.set_ylabel(f"{cls}\nF/F_mean", fontsize=10)
    for ax in (ax_g, ax_e):
        ax.axhline(1.0, color="gray", lw=0.4, ls=":")
        ax.tick_params(labelsize=7)
    chosen_rows.append({
        "neuron_class": cls,
        "fold_change_median": float(mw_row["fold_change_median"]),
        "gfp_dataset_code": rep_g["dataset_code"],
        "gfp_CV": rep_g["CV"],
        "gfp_trace_col": rep_g["trace_col"],
        "camp_dataset_code": rep_e["dataset_code"],
        "camp_CV": rep_e["CV"],
        "camp_trace_col": rep_e["trace_col"],
    })

axes[-1, 0].set_xlabel("frame (GFP, 1600 frames)")
axes[-1, 1].set_xlabel("frame (cAMP, 800 frames)")
fig.suptitle(
    "Top 5 middle-block anchors by CV fold change (exp / GFP)\n"
    "representative animal = closest to mean CV for that class",
    fontsize=11, y=1.0,
)
fig.tight_layout(rect=[0, 0, 1, 0.985])
out = FIG_DIR / "20_top5_middle_block_traces.png"
fig.savefig(out, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"\nSaved {out}")

pd.DataFrame(chosen_rows).to_csv(
    TBL_DIR / "11_top5_middle_block_chosen_animals.csv", index=False)
print(f"Saved {TBL_DIR/'11_top5_middle_block_chosen_animals.csv'}")
