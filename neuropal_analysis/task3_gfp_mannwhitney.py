"""
Per-anchor Mann-Whitney U test: is the experimental CV distribution shifted
above the same-class GFP CV distribution?

Test: one-sided Mann-Whitney U with alternative = "greater". H0 = experimental
CV is not greater than GFP CV; H1 = experimental > GFP.

Effect size: rank-biserial correlation r = 1 - 2U/(n_exp * n_gfp). r = +1 means
every experimental dot is above every GFP dot for that class. r = 0 means
distributions overlap evenly. Negative r means experimental is BELOW GFP
(motion-only neurons in clean strain look more variable than the labeled
neuron in experimental — usually a registration mis-match).

Multiple testing: 70 anchors, Benjamini-Hochberg FDR at q = 0.05.

Reads:
  - tables/05_gfp_cv_per_class.csv         per-class GFP CVs
  - tables/03_cv_per_neuron_per_animal.csv per-animal experimental anchor CVs
  - tables/02_anchor_neurons.csv

Writes:
  - tables/06_anchor_mannwhitney.csv       full per-anchor test results
  - figures/15_per_anchor_with_mw.png      figure 14 + p-value & FDR flag per
                                            panel; significant anchors framed
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"
FDR_Q = 0.05


def bh_fdr(pvals: np.ndarray, q: float = FDR_Q) -> np.ndarray:
    """Returns boolean significance mask under Benjamini-Hochberg FDR."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    thresh = q * (np.arange(1, n + 1) / n)
    below = ranked <= thresh
    if not below.any():
        return np.zeros(n, dtype=bool)
    cutoff = np.max(np.where(below)[0])
    sig = np.zeros(n, dtype=bool)
    sig[order[: cutoff + 1]] = True
    return sig


# --- Load data ---
gfp = pd.read_csv(TBL_DIR / "05_gfp_cv_per_class.csv")
exp = pd.read_csv(TBL_DIR / "03_cv_per_neuron_per_animal.csv")
exp = exp[exp.is_anchor]
anchors = pd.read_csv(TBL_DIR / "02_anchor_neurons.csv")["neuron_class"].tolist()


# --- Per-anchor Mann-Whitney one-sided (exp > GFP) ---
rows = []
for cls in anchors:
    g = gfp.loc[gfp.neuron_class == cls, "CV"].values
    e = exp.loc[exp.neuron_class == cls, "CV"].values
    if len(g) < 3 or len(e) < 3:
        rows.append({
            "neuron_class": cls,
            "n_exp": len(e), "n_gfp": len(g),
            "exp_median": float(np.median(e)) if len(e) else np.nan,
            "gfp_median": float(np.median(g)) if len(g) else np.nan,
            "fold_change_median": (
                float(np.median(e)) / float(np.median(g))
                if len(e) and len(g) and np.median(g) > 0 else np.nan
            ),
            "U": np.nan, "p_value": np.nan,
            "rank_biserial_r": np.nan,
            "note": "insufficient n (< 3 either group)",
        })
        continue
    try:
        U, p = mannwhitneyu(e, g, alternative="greater")
        r = 1.0 - 2.0 * U / (len(e) * len(g))  # note: U here is "U for exp"
        rows.append({
            "neuron_class": cls,
            "n_exp": len(e), "n_gfp": len(g),
            "exp_median": float(np.median(e)),
            "gfp_median": float(np.median(g)),
            "fold_change_median": float(np.median(e)) / float(np.median(g))
            if np.median(g) > 0 else np.nan,
            "U": float(U), "p_value": float(p),
            "rank_biserial_r": float(-r),  # flip so + = exp > gfp
            "note": "",
        })
    except Exception as exc:
        rows.append({
            "neuron_class": cls,
            "n_exp": len(e), "n_gfp": len(g),
            "exp_median": float(np.median(e)),
            "gfp_median": float(np.median(g)),
            "fold_change_median": np.nan,
            "U": np.nan, "p_value": np.nan,
            "rank_biserial_r": np.nan,
            "note": f"error: {exc}",
        })

mw = pd.DataFrame(rows)

# --- FDR over the testable anchors ---
testable = mw["p_value"].notna()
mw["fdr_significant"] = False
if testable.any():
    sig = bh_fdr(mw.loc[testable, "p_value"].values, q=FDR_Q)
    mw.loc[testable, "fdr_significant"] = sig

mw = mw.sort_values(["fdr_significant", "p_value"],
                     ascending=[False, True]).reset_index(drop=True)
mw.to_csv(TBL_DIR / "06_anchor_mannwhitney.csv", index=False)

n_test = int(testable.sum())
n_sig = int(mw["fdr_significant"].sum())
print(f"Anchors testable (n_exp >= 3 and n_gfp >= 3): {n_test} of {len(mw)}")
print(f"Anchors significantly above GFP (BH-FDR q = {FDR_Q}): {n_sig}")
print()
print("=== Top 20 by smallest p-value ===")
cols = ["neuron_class", "n_exp", "n_gfp", "exp_median", "gfp_median",
        "fold_change_median", "p_value", "rank_biserial_r", "fdr_significant"]
print(mw[cols].head(20).to_string(index=False))
print()
print("=== Non-significant anchors (p > FDR cutoff) ===")
print(mw[~mw.fdr_significant & testable][cols].to_string(index=False))


# --- Per-anchor panel figure with p-value + significance frame ---
order = (exp.groupby("neuron_class")["CV"].median()
         .sort_values(ascending=False).index.tolist())

N_COLS = 7
N_ROWS = int(np.ceil(len(order) / N_COLS))
fig, axes = plt.subplots(N_ROWS, N_COLS,
                          figsize=(N_COLS * 2.0, N_ROWS * 1.7),
                          sharex=True, sharey=True)
axes_flat = axes.ravel()
rng = np.random.default_rng(0)
x_gfp, x_exp, x_jit = 0.0, 1.0, 0.15

mw_by_class = mw.set_index("neuron_class")

for i, ax in enumerate(axes_flat):
    if i >= len(order):
        ax.axis("off"); continue
    cls = order[i]
    g = gfp.loc[gfp.neuron_class == cls, "CV"].values
    e = exp.loc[exp.neuron_class == cls, "CV"].values
    gjit = rng.normal(x_gfp, x_jit / 2.5, size=len(g))
    ejit = rng.normal(x_exp, x_jit / 2.5, size=len(e))
    ax.scatter(gjit, g, s=22, color="#666666", alpha=0.7,
                edgecolor="black", linewidth=0.3)
    ax.scatter(ejit, e, s=22, color="C0", alpha=0.85,
                edgecolor="black", linewidth=0.3)
    if len(g):
        m = float(np.median(g))
        ax.plot([x_gfp - x_jit, x_gfp + x_jit], [m, m],
                color="#333333", lw=1.2)
    if len(e):
        m = float(np.median(e))
        ax.plot([x_exp - x_jit, x_exp + x_jit], [m, m],
                color="C3", lw=1.4)
    ax.set_xticks([x_gfp, x_exp])
    ax.set_xticklabels([f"GFP\n(n={len(g)})",
                        f"Exp\n(n={len(e)})"], fontsize=6)
    ax.set_yscale("log")
    # p-value annotation
    if cls in mw_by_class.index:
        info = mw_by_class.loc[cls]
        p = info["p_value"]
        r = info["rank_biserial_r"]
        sig = bool(info["fdr_significant"])
        if not np.isnan(p):
            p_str = f"p={p:.1e}" if p < 0.001 else f"p={p:.3f}"
            ax.text(0.5, 0.95, p_str + (f"  *" if sig else ""),
                    transform=ax.transAxes, ha="center", va="top",
                    fontsize=6,
                    color="C2" if sig else "black",
                    fontweight="bold" if sig else "normal")
        if sig:
            for spine in ax.spines.values():
                spine.set_edgecolor("C2"); spine.set_linewidth(1.5)
    ax.set_title(cls, fontsize=8)
    ax.tick_params(axis="y", labelsize=6)
    ax.grid(axis="y", alpha=0.3, which="both")

for r in range(N_ROWS):
    axes[r, 0].set_ylabel("CV (log)", fontsize=7)

fig.suptitle(
    f"Per-anchor CV with Mann-Whitney one-sided p-value (exp > GFP) and "
    f"BH-FDR (q = {FDR_Q}). "
    f"Green frame + asterisk = FDR-significant ({n_sig} of {n_test} testable).",
    fontsize=10, y=0.998,
)
fig.tight_layout(rect=[0, 0, 1, 0.985])
out = FIG_DIR / "15_per_anchor_with_mw.png"
fig.savefig(out, bbox_inches="tight", dpi=130)
plt.close(fig)
print(f"\nSaved {out}")
print(f"Saved {TBL_DIR/'06_anchor_mannwhitney.csv'}")
