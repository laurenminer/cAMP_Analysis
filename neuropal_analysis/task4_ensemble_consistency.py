"""
Task 4 (cAMP experimental only): for each neuropal-bearing animal, cluster ALL
that animal's neurons (K-means on the full N_neurons axis), then look at which
NAMED neurons end up in the same cluster. Aggregate across animals to find
neuron-class pairs that consistently fall together.

Output is a co-clustering matrix: for each pair (class A, class B), the
fraction of animals (where both are matched) in which they ended up in the
same cluster. Cluster IDs are arbitrary across animals — the pairwise
"same cluster?" question doesn't depend on label alignment.

K is a config knob; default K = 3 (matches prior work). We also run K=5 as a
sanity check that the pattern survives a finer partition.

Reads:
  - all 8 neuropal-bearing cAMP H5s (via neuropal_utils)
  - tables/02_anchor_neurons.csv  (for anchor highlight)

Writes:
  - tables/07_per_animal_cluster_membership.csv  one row per (animal, class)
  - tables/08_coclustering_frequency_k{K}.csv    wide matrix of co-freq
  - figures/16_coclustering_heatmap_k{K}.png     hierarchically-ordered heatmap
  - figures/17_anchor_coclustering_heatmap_k{K}.png  same, but restricted to
                                                     the 70 anchor classes
"""

import sys
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

# the parent folder cAMP_Analysis/ holds alignment_utils.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import alignment_utils as au   # noqa: E402
import neuropal_utils as nu    # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"
RNG_SEED = 0
K_VALUES = (3, 5)
MIN_ANIMALS_BOTH = 2   # only include pairs present in >= this many animals
ANCHOR_K_FOR_PRIMARY_FIGURE = 3


# --- 1. Per-animal: cluster + record named-neuron cluster IDs ---
census = pd.read_csv(TBL_DIR / "02_neuropal_census.csv")
codes = census.loc[census.has_neuropal, "dataset_code"].tolist()
print(f"Neuropal cAMP animals: {len(codes)}")

anchors = set(pd.read_csv(TBL_DIR / "02_anchor_neurons.csv")["neuron_class"])

# membership[K] -> list of rows
membership_rows = []
for K in K_VALUES:
    for code in codes:
        ds = nu.load_neuropal_dataset(code)
        labels = au.cluster_neurons(ds.traces, K=K, random_state=RNG_SEED)
        matched = nu.matched_named_neurons(ds)
        matched_best = (matched.sort_values("registration_confidence",
                                             ascending=False)
                         .drop_duplicates(subset="neuron_class", keep="first"))
        for _, row in matched_best.iterrows():
            col = int(row["trace_col"])
            membership_rows.append({
                "K": K,
                "dataset_code": code,
                "neuron_class": row["neuron_class"],
                "is_anchor": row["neuron_class"] in anchors,
                "trace_col": col,
                "cluster_id": int(labels[col]),
            })

mem = pd.DataFrame(membership_rows)
mem.to_csv(TBL_DIR / "07_per_animal_cluster_membership.csv", index=False)
print(f"Wrote {len(mem)} (K, animal, class) rows")


# --- 2. Co-clustering frequency matrix per K ---
def coclustering_matrix(K: int):
    sub = mem[mem.K == K]
    pair_same = defaultdict(int)   # (A, B) -> # animals both present + same cluster
    pair_both = defaultdict(int)   # (A, B) -> # animals both present
    for code, df in sub.groupby("dataset_code"):
        classes = df["neuron_class"].values
        clusters = df["cluster_id"].values
        for i in range(len(classes)):
            for j in range(i + 1, len(classes)):
                a, b = sorted([classes[i], classes[j]])
                pair_both[(a, b)] += 1
                if clusters[i] == clusters[j]:
                    pair_same[(a, b)] += 1
    rows = []
    for (a, b), n_both in pair_both.items():
        if n_both < MIN_ANIMALS_BOTH:
            continue
        rows.append({"class_a": a, "class_b": b,
                     "n_both": n_both, "n_same": pair_same[(a, b)],
                     "co_freq": pair_same[(a, b)] / n_both})
    return pd.DataFrame(rows)


for K in K_VALUES:
    pairs = coclustering_matrix(K)
    pairs.to_csv(TBL_DIR / f"08_coclustering_frequency_k{K}.csv", index=False)
    print(f"K={K}: {len(pairs)} pairs (>= {MIN_ANIMALS_BOTH} animals both)")


# --- 3. Heatmaps, hierarchical ordering ---
def square_matrix(pairs_df: pd.DataFrame, classes: list[str]) -> np.ndarray:
    M = np.full((len(classes), len(classes)), np.nan)
    idx = {c: i for i, c in enumerate(classes)}
    for _, r in pairs_df.iterrows():
        i, j = idx[r["class_a"]], idx[r["class_b"]]
        M[i, j] = r["co_freq"]; M[j, i] = r["co_freq"]
    np.fill_diagonal(M, 1.0)
    return M


def plot_heatmap(M: np.ndarray, classes: list[str], title: str,
                 fname: str, anchor_set: set[str] | None = None):
    # Hierarchical order using 1 - co_freq as a distance
    D = 1.0 - M
    np.fill_diagonal(D, 0.0)
    D = np.nan_to_num(D, nan=1.0)
    # symmetrise
    D = (D + D.T) / 2
    cond = squareform(D, checks=False)
    Z = linkage(cond, method="average")
    order = leaves_list(Z)

    M_ord = M[order][:, order]
    classes_ord = [classes[i] for i in order]

    fig, ax = plt.subplots(figsize=(max(8, 0.14 * len(classes_ord)),
                                     max(8, 0.14 * len(classes_ord))))
    im = ax.imshow(M_ord, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(classes_ord)))
    ax.set_yticks(np.arange(len(classes_ord)))
    ax.set_xticklabels(classes_ord, rotation=90, fontsize=5)
    ax.set_yticklabels(classes_ord, fontsize=5)
    if anchor_set:
        for i, c in enumerate(classes_ord):
            if c in anchor_set:
                ax.get_xticklabels()[i].set_fontweight("bold")
                ax.get_yticklabels()[i].set_fontweight("bold")
                ax.get_xticklabels()[i].set_color("C3")
                ax.get_yticklabels()[i].set_color("C3")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("P(same cluster | both matched)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(fname, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  saved {fname}")


for K in K_VALUES:
    pairs = pd.read_csv(TBL_DIR / f"08_coclustering_frequency_k{K}.csv")
    classes_all = sorted(set(pairs.class_a) | set(pairs.class_b))
    print(f"K={K}: building heatmap for {len(classes_all)} classes")
    M = square_matrix(pairs, classes_all)
    plot_heatmap(
        M, classes_all,
        title=f"cAMP cross-animal co-clustering, K={K}  "
              f"({len(codes)} animals, anchors in red)",
        fname=str(FIG_DIR / f"16_coclustering_heatmap_k{K}.png"),
        anchor_set=anchors,
    )
    # Anchor-only version
    classes_anch = [c for c in classes_all if c in anchors]
    print(f"  anchor-only heatmap: {len(classes_anch)} classes")
    if len(classes_anch) > 1:
        M_anch = square_matrix(pairs[
            pairs.class_a.isin(anchors) & pairs.class_b.isin(anchors)
        ], classes_anch)
        plot_heatmap(
            M_anch, classes_anch,
            title=f"cAMP co-clustering, ANCHORS only, K={K}  "
                  f"({len(codes)} animals)",
            fname=str(FIG_DIR / f"17_anchor_coclustering_heatmap_k{K}.png"),
        )


# --- 4. Highlight the strongest co-clustering pairs ---
for K in K_VALUES:
    pairs = pd.read_csv(TBL_DIR / f"08_coclustering_frequency_k{K}.csv")
    n_top_anchor = 0
    print(f"\n=== K={K}: top 25 highest-co-freq pairs (>= {MIN_ANIMALS_BOTH} animals both) ===")
    top = (pairs.sort_values(["co_freq", "n_both"], ascending=[False, False])
           .head(25))
    print(top[["class_a", "class_b", "n_both", "n_same", "co_freq"]]
          .to_string(index=False))
