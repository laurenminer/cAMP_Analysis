"""
Re-plot the GFP anchor co-clustering heatmap (figure 19) using the same row /
column order as the cAMP version (figure 17). This makes the two figures
directly comparable position-by-position.

The cAMP ordering comes from hierarchical clustering on (1 - cAMP_co_freq).
We compute that ordering once per K, then apply it to the GFP matrix.

Reads:
  - tables/08_coclustering_frequency_k{K}.csv (cAMP)
  - tables/10_gfp_coclustering_frequency_k{K}.csv (GFP)
  - tables/02_anchor_neurons.csv

Writes:
  - figures/19b_gfp_anchor_coclustering_heatmap_k{K}_camp_ordered.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"

anchors = set(pd.read_csv(TBL_DIR / "02_anchor_neurons.csv")["neuron_class"])


def square(pairs_df, classes):
    M = np.full((len(classes), len(classes)), np.nan)
    idx = {c: i for i, c in enumerate(classes)}
    for _, r in pairs_df.iterrows():
        i, j = idx[r["class_a"]], idx[r["class_b"]]
        M[i, j] = r["co_freq"]; M[j, i] = r["co_freq"]
    np.fill_diagonal(M, 1.0)
    return M


def hierarchy_order(M):
    D = 1.0 - M
    np.fill_diagonal(D, 0.0)
    D = np.nan_to_num(D, nan=1.0)
    D = (D + D.T) / 2
    cond = squareform(D, checks=False)
    Z = linkage(cond, method="average")
    return leaves_list(Z)


for K in (3, 5):
    print(f"=== K={K} ===")
    camp = pd.read_csv(TBL_DIR / f"08_coclustering_frequency_k{K}.csv")
    gfp = pd.read_csv(TBL_DIR / f"10_gfp_coclustering_frequency_k{K}.csv")

    # anchor-only restrictions
    camp_a = camp[camp.class_a.isin(anchors) & camp.class_b.isin(anchors)]
    gfp_a = gfp[gfp.class_a.isin(anchors) & gfp.class_b.isin(anchors)]

    # Class universe = union (so GFP plot has every anchor row even if a few
    # are missing from one of the two pair tables). Order is set by cAMP.
    camp_classes_all = sorted(set(camp_a.class_a) | set(camp_a.class_b))
    print(f"  cAMP anchor classes: {len(camp_classes_all)}")

    M_camp = square(camp_a, camp_classes_all)
    order_idx = hierarchy_order(M_camp)
    classes_ord = [camp_classes_all[i] for i in order_idx]

    # Build GFP matrix in the SAME class order; some classes may not appear in
    # any GFP pair — they'll just show as a NaN row/column (rendered white).
    M_gfp = square(gfp_a, classes_ord)

    fig, ax = plt.subplots(figsize=(max(8, 0.14 * len(classes_ord)),
                                     max(8, 0.14 * len(classes_ord))))
    im = ax.imshow(M_gfp, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(classes_ord)))
    ax.set_yticks(np.arange(len(classes_ord)))
    ax.set_xticklabels(classes_ord, rotation=90, fontsize=5)
    ax.set_yticklabels(classes_ord, fontsize=5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("P(same cluster | both matched)")
    ax.set_title(
        f"GFP co-clustering, ANCHORS only, K={K}  "
        f"(rows/cols ordered to match cAMP)",
        fontsize=10,
    )
    fig.tight_layout()
    out = FIG_DIR / f"19b_gfp_anchor_coclustering_heatmap_k{K}_camp_ordered.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  saved {out}")
