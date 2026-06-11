"""
Mirror of Task 4 on the GFP recordings. For each GFP animal, K-means cluster
all neurons (K=3 and K=5), then look at which NAMED neurons end up in the same
cluster. Aggregate across animals to find pairs that consistently co-cluster.

For an ideal motion-only dataset we'd expect the co-clustering matrix to look
mostly featureless. Real signal (shared bleach decay, shared imaging artifact,
or — interestingly — true neural correlations from the unrelated co-expressed
GFP) would show up as block structure.

Inputs (read-only, NOT written to):
  - gfp_extracted/<code>/traces_array_F_Fmean.csv  (Julia row-major n × t)
  - gfp_extracted/<code>/roi_matches.csv            catalog -> trace col
  - /storage/.../panneuralGFP_new/.../<code>_output/neuropal_label/labels.csv
  - tables/02_anchor_neurons.csv

Outputs (all under neuropal_analysis/):
  - tables/09_gfp_per_animal_cluster_membership.csv
  - tables/10_gfp_coclustering_frequency_k{K}.csv
  - figures/18_gfp_coclustering_heatmap_k{K}.png
  - figures/19_gfp_anchor_coclustering_heatmap_k{K}.png
"""

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"
GFP_DIR = OUT_DIR / "gfp_extracted"
GFP_SRC = Path("/storage/fs/store1/shared/panneuralGFP_new/data_processed")

RNG_SEED = 0
K_VALUES = (3, 5)
MIN_ANIMALS_BOTH = 2


def zscore_per_neuron(traces_T_by_N: np.ndarray) -> np.ndarray:
    """Z-score along time so each neuron has mean 0, std 1 (matches what the
    cAMP trace_array stores; gives k-means an isometric scale to work on)."""
    mu = traces_T_by_N.mean(axis=0, keepdims=True)
    sd = traces_T_by_N.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (traces_T_by_N - mu) / sd


# --- 1. Per-GFP-animal: cluster + record named-neuron cluster IDs ---
gfp_codes = sorted([p.name for p in GFP_DIR.iterdir() if p.is_dir()])
print(f"Found {len(gfp_codes)} GFP dataset folders")

anchors = set(pd.read_csv(TBL_DIR / "02_anchor_neurons.csv")["neuron_class"])

membership_rows = []
usable = []
for code in gfp_codes:
    traces_csv = GFP_DIR / code / "traces_array_F_Fmean.csv"
    rm_csv = GFP_DIR / code / "roi_matches.csv"
    labels_csv = GFP_SRC / f"{code}_output" / "neuropal_label" / "labels.csv"
    if not (traces_csv.exists() and rm_csv.exists() and labels_csv.exists()):
        print(f"  [{code}] missing files, skipping")
        continue
    # Julia row-major (n_neurons, n_t) -> transpose to (T, N) for clustering
    arr = pd.read_csv(traces_csv, header=None).values
    traces = arr.T            # shape (T, N)
    traces_z = zscore_per_neuron(traces)
    N = traces_z.shape[1]
    roi_map = pd.read_csv(rm_csv)
    labels_df = pd.read_csv(labels_csv)
    merged = labels_df.merge(roi_map, left_on="ROI ID", right_on="catalog_idx",
                             how="left")
    merged = merged[(merged["trace_col_1indexed"] > 0) &
                    (merged["Neuron Class"] != "UNKNOWN")]
    merged = (merged.sort_values("registration_confidence", ascending=False)
              .drop_duplicates(subset="Neuron Class", keep="first"))
    print(f"  [{code}] N={N}  matched-named classes = {len(merged)}")
    if len(merged) < 2:
        continue
    usable.append(code)
    for K in K_VALUES:
        km = KMeans(n_clusters=K, random_state=RNG_SEED, n_init=10)
        clu = km.fit_predict(traces_z.T)   # cluster on (N, T) just like cAMP
        for _, row in merged.iterrows():
            col = int(row["trace_col_1indexed"]) - 1
            if col < 0 or col >= N:
                continue
            membership_rows.append({
                "K": K,
                "dataset_code": code,
                "neuron_class": row["Neuron Class"],
                "is_anchor": row["Neuron Class"] in anchors,
                "trace_col": col,
                "cluster_id": int(clu[col]),
            })

mem = pd.DataFrame(membership_rows)
mem.to_csv(TBL_DIR / "09_gfp_per_animal_cluster_membership.csv", index=False)
print(f"\nUsable GFP datasets: {len(usable)}")
print(f"Wrote {len(mem)} (K, animal, class) rows")


# --- 2. Co-clustering frequency per K ---
def coclustering_matrix(K: int) -> pd.DataFrame:
    sub = mem[mem.K == K]
    same = defaultdict(int); both = defaultdict(int)
    for code, df in sub.groupby("dataset_code"):
        classes = df["neuron_class"].values
        clusters = df["cluster_id"].values
        for i in range(len(classes)):
            for j in range(i + 1, len(classes)):
                a, b = sorted([classes[i], classes[j]])
                both[(a, b)] += 1
                if clusters[i] == clusters[j]:
                    same[(a, b)] += 1
    rows = []
    for (a, b), n_both in both.items():
        if n_both < MIN_ANIMALS_BOTH:
            continue
        rows.append({"class_a": a, "class_b": b,
                     "n_both": n_both, "n_same": same[(a, b)],
                     "co_freq": same[(a, b)] / n_both})
    return pd.DataFrame(rows)


for K in K_VALUES:
    pairs = coclustering_matrix(K)
    pairs.to_csv(TBL_DIR / f"10_gfp_coclustering_frequency_k{K}.csv", index=False)
    print(f"K={K}: {len(pairs)} pairs (>= {MIN_ANIMALS_BOTH} animals both)")


# --- 3. Heatmaps ---
def square_matrix(pairs_df: pd.DataFrame, classes: list[str]) -> np.ndarray:
    M = np.full((len(classes), len(classes)), np.nan)
    idx = {c: i for i, c in enumerate(classes)}
    for _, r in pairs_df.iterrows():
        i, j = idx[r["class_a"]], idx[r["class_b"]]
        M[i, j] = r["co_freq"]; M[j, i] = r["co_freq"]
    np.fill_diagonal(M, 1.0)
    return M


def plot_heatmap(M, classes, title, fname, anchor_set=None):
    D = 1.0 - M
    np.fill_diagonal(D, 0.0)
    D = np.nan_to_num(D, nan=1.0)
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
    pairs = pd.read_csv(TBL_DIR / f"10_gfp_coclustering_frequency_k{K}.csv")
    classes_all = sorted(set(pairs.class_a) | set(pairs.class_b))
    print(f"K={K}: building heatmap for {len(classes_all)} classes "
          f"({len(usable)} GFP animals)")
    M = square_matrix(pairs, classes_all)
    plot_heatmap(
        M, classes_all,
        title=f"GFP cross-animal co-clustering, K={K}  "
              f"({len(usable)} GFP animals, anchors in red)",
        fname=str(FIG_DIR / f"18_gfp_coclustering_heatmap_k{K}.png"),
        anchor_set=anchors,
    )
    # Anchor-only
    classes_anch = [c for c in classes_all if c in anchors]
    print(f"  anchor-only heatmap: {len(classes_anch)} classes")
    if len(classes_anch) > 1:
        M_anch = square_matrix(
            pairs[pairs.class_a.isin(anchors) & pairs.class_b.isin(anchors)],
            classes_anch,
        )
        plot_heatmap(
            M_anch, classes_anch,
            title=f"GFP co-clustering, ANCHORS only, K={K}  "
                  f"({len(usable)} GFP animals)",
            fname=str(FIG_DIR / f"19_gfp_anchor_coclustering_heatmap_k{K}.png"),
        )


# --- 4. Print top-25 most consistent pairs per K ---
for K in K_VALUES:
    pairs = pd.read_csv(TBL_DIR / f"10_gfp_coclustering_frequency_k{K}.csv")
    print(f"\n=== GFP K={K}: top 25 highest-co-freq pairs ===")
    top = (pairs.sort_values(["co_freq", "n_both"],
                             ascending=[False, False]).head(25))
    print(top[["class_a", "class_b", "n_both", "n_same", "co_freq"]]
          .to_string(index=False))
