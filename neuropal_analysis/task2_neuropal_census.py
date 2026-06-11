"""
Task 2: census of which 2025_cAMPWBITest datasets carry NeuroPAL registration,
and how often each neuron identity is matched across animals.

Outputs (in neuropal_analysis/tables/ and figures/):
  - tables/02_neuropal_census.csv     one row per dataset, has_neuropal + counts
  - tables/02_animal_x_class.csv      binary matrix: animal x neuron class
  - tables/02_anchor_neurons.csv      neurons matched in >= half the neuropal-bearing animals
  - figures/07_neuron_match_frequency.png   bar plot, x = neuron class, y = n animals
"""

# %% Cell 1 — imports
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import neuropal_utils as nu

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"


# %% Cell 2 — iterate datasets, build per-animal mapping
codes = nu.list_all_dataset_codes()
print(f"Discovered {len(codes)} dataset codes under data_processed/")

census_rows = []
per_animal_classes: dict[str, set[str]] = {}   # animal -> set of matched neuron classes
per_animal_full: dict[str, pd.DataFrame] = {}  # animal -> matched_named_neurons df

for code in codes:
    h5 = nu.find_h5(code)
    if h5 is None:
        census_rows.append({"dataset_code": code, "has_neuropal": False,
                            "roi_match_length": None,
                            "n_matched_named": None,
                            "h5_source_folder": "missing"})
        continue
    csv_path = nu.find_labels_csv(code)
    if csv_path is None:
        census_rows.append({"dataset_code": code, "has_neuropal": False,
                            "roi_match_length": None,
                            "n_matched_named": None,
                            "h5_source_folder": h5.parent.name})
        continue
    try:
        ds = nu.load_neuropal_dataset(code)
    except Exception as e:
        print(f"  [{code}] failed to load: {e}")
        continue
    if not ds.has_neuropal:
        census_rows.append({"dataset_code": code, "has_neuropal": False,
                            "roi_match_length": None,
                            "n_matched_named": None,
                            "h5_source_folder": h5.parent.name})
        continue
    matched_df = nu.matched_named_neurons(ds)
    classes = set(matched_df["neuron_class"]) if len(matched_df) else set()
    per_animal_classes[code] = classes
    per_animal_full[code] = matched_df
    census_rows.append({
        "dataset_code": code,
        "has_neuropal": True,
        "roi_match_length": len(ds.roi_match),
        "n_matched_named": len(classes),
        "h5_source_folder": h5.parent.name,
    })
    print(f"  [{code}] {len(classes)} matched-named neuron classes")

census = pd.DataFrame(census_rows).sort_values("dataset_code").reset_index(drop=True)
census.to_csv(TBL_DIR / "02_neuropal_census.csv", index=False)
print(f"\nWrote {TBL_DIR/'02_neuropal_census.csv'}")
print(f"  has_neuropal = True in {int(census['has_neuropal'].sum())} of {len(census)}")
print(census.to_string(index=False))


# %% Cell 3 — aggregate: count n_animals containing each class
all_classes: Counter[str] = Counter()
for classes in per_animal_classes.values():
    all_classes.update(classes)

neuropal_animals = sorted(per_animal_classes.keys())
n_neuropal_animals = len(neuropal_animals)
print(f"\nUnion across {n_neuropal_animals} neuropal-bearing animals: "
      f"{len(all_classes)} distinct neuron classes")

freq = (pd.DataFrame(
    [(c, n) for c, n in all_classes.items()],
    columns=["neuron_class", "n_animals_with_match"])
        .sort_values(["n_animals_with_match", "neuron_class"],
                     ascending=[False, True])
        .reset_index(drop=True))
freq["fraction_of_animals"] = freq["n_animals_with_match"] / n_neuropal_animals

# Binary matrix: rows = neuron classes, cols = animals
matrix_rows = []
for c in freq["neuron_class"]:
    row = {"neuron_class": c}
    for a in neuropal_animals:
        row[a] = int(c in per_animal_classes.get(a, set()))
    matrix_rows.append(row)
animal_x_class = pd.DataFrame(matrix_rows)
animal_x_class.to_csv(TBL_DIR / "02_animal_x_class.csv", index=False)
print(f"Wrote {TBL_DIR/'02_animal_x_class.csv'}")


# %% Cell 4 — anchor list (classes in >= half the neuropal animals)
THRESHOLD = n_neuropal_animals / 2
anchors = freq[freq["n_animals_with_match"] >= THRESHOLD].copy()
anchors.to_csv(TBL_DIR / "02_anchor_neurons.csv", index=False)
print(f"\nAnchor neurons (matched in >= {THRESHOLD:.0f} of {n_neuropal_animals} animals): "
      f"{len(anchors)}")
print(anchors.head(30).to_string(index=False))


# %% Cell 5 — bar plots of frequency
plt.rcParams["figure.dpi"] = 110

# Plot A: only classes appearing in >= 2 animals (the meaningful tail);
# horizontal bars so all labels are readable.
freq_main = freq[freq["n_animals_with_match"] >= 2].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8, max(6, 0.14 * len(freq_main))))
ys = np.arange(len(freq_main))
colors = ["#377eb8" if n >= THRESHOLD else "#cccccc"
          for n in freq_main["n_animals_with_match"]]
ax.barh(ys, freq_main["n_animals_with_match"], color=colors,
        edgecolor="black", linewidth=0.3)
ax.axvline(THRESHOLD, color="C3", lw=0.8, ls="--",
           label=f"anchor threshold (N/2 = {THRESHOLD:.1f})")
ax.set_yticks(ys)
ax.set_yticklabels(freq_main["neuron_class"], fontsize=6)
ax.invert_yaxis()
ax.set_xlabel(f"# animals (of {n_neuropal_animals})")
ax.set_title(
    f"Neuron-class match frequency across {n_neuropal_animals} "
    f"neuropal-bearing animals\n"
    f"(showing {len(freq_main)} of {len(freq)} classes seen in >= 2 animals; "
    f"{len(anchors)} blue bars = anchors)"
)
ax.set_xlim(0, n_neuropal_animals + 0.2)
ax.legend(fontsize=8, loc="lower right")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
out = FIG_DIR / "07_neuron_match_frequency.png"
fig.savefig(out, bbox_inches="tight", dpi=120)
plt.close(fig)
print(f"\nSaved {out}")

# Plot B: small companion histogram of n_animals counts (how many classes
# show up in exactly 1, 2, ..., N animals).
fig, ax = plt.subplots(figsize=(7, 3.5))
bins = np.arange(0.5, n_neuropal_animals + 1.5, 1)
counts, _ = np.histogram(freq["n_animals_with_match"], bins=bins)
xs = np.arange(1, n_neuropal_animals + 1)
ax.bar(xs, counts, color="C0", edgecolor="black", linewidth=0.3)
ax.axvline(THRESHOLD, color="C3", lw=0.8, ls="--",
           label=f"anchor threshold")
for x, c in zip(xs, counts):
    if c > 0:
        ax.text(x, c, str(int(c)), ha="center", va="bottom", fontsize=8)
ax.set_xticks(xs)
ax.set_xlabel("# animals a neuron class is matched in")
ax.set_ylabel("# distinct neuron classes")
ax.set_title("Distribution: how reproducible is identification across animals?")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
out2 = FIG_DIR / "08_neuron_match_distribution.png"
fig.savefig(out2, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"Saved {out2}")


# %% Cell 6 — verification cross-check
import subprocess
n_label_csvs = int(subprocess.run(
    ["bash", "-lc",
     "ls /store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed/*_output*/neuropal_label/labels.csv 2>/dev/null | wc -l"],
    capture_output=True, text=True
).stdout.strip())
print(f"\nVerification: bash find says {n_label_csvs} labels.csv files exist; "
      f"our census counted has_neuropal=True in {int(census['has_neuropal'].sum())}.")
