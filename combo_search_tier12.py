"""
Tier 12 (final-ish): rigorous evaluation of the SA winner.

  A. Apply the SA-winning subset to all 22 datasets we did NOT use during
     search. For each: build features, fit pc1_median_sm4 target, evaluate
     the same subset+model with 5-fold time-block CV. Reports an honest
     generalization estimate.
  B. Leave-one-animal-out validation on the 4 training datasets.
  C. Bootstrap CI on the SA winner's per-animal AUC.
  D. Smaller-subset search: does a 5-10 feature subset do just as well?
  E. Final population search (genetic-style with crossover) seeded from
     the SA winner.
"""

from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import alignment_utils as au
import feature_library as fl
from combo_search import (
    DATA_ROOT, LEADERBOARD, N_BLOCKS, RNG_SEED,
    cv_auc, find_h5, load_all_datasets, log_result, time_block_splits,
)
from combo_search_tier7 import target_pc1_median_smoothed
from combo_search_tier8 import median_auc_ranking


def make_rf(n_estimators=500, max_depth=5):
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=1, class_weight="balanced",
        random_state=RNG_SEED, n_jobs=-1,
    )


TRAIN_CODES = ["2025-09-25-07", "2025-09-18-01", "2025-09-11-04", "2025-10-15-02"]


def all_available_codes():
    """Datasets with available H5; excludes training codes."""
    seen = set(TRAIN_CODES)
    all_dirs = sorted(
        p for p in DATA_ROOT.glob("*_output")
        if "_output_bad" not in p.name
        and "_output_original" not in p.name
        and "rerunwoldpreprocessing" not in p.name
    )
    out = []
    for p in all_dirs:
        code = p.name.replace("_output", "")
        if code in seen:
            continue
        h5 = find_h5(code)
        if h5 is not None:
            out.append(code)
    return out


def main():
    print("Loading the 4 training datasets...")
    per_dataset = load_all_datasets()
    primary_sm = 4
    targets_train = {c: target_pc1_median_smoothed(d["ds"].traces, primary_sm)
                     for c, d in per_dataset.items()}
    target_name = f"pc1_median_sm{primary_sm}"

    # find current SA-winning subset (and second-best for sanity)
    lb = pd.read_csv(LEADERBOARD).sort_values("min_cv_auc", ascending=False)
    sa_winners = lb[lb.technique.str.startswith("sa_") & ~lb.technique.str.startswith("verify_")].head(5)
    sa_top = sa_winners.iloc[0]
    sa_top_feats = json.loads(sa_top["features"])
    print(f"SA top: {sa_top['technique']}  size={len(sa_top_feats)}  "
          f"orig_min_cv_auc={sa_top['min_cv_auc']:.3f}")

    # ============================================================
    # A) Generalize to unseen datasets
    # ============================================================
    print("\n" + "=" * 60 + "\nA) Apply SA winner to UNSEEN datasets\n" + "=" * 60)
    held_out_codes = all_available_codes()
    print(f"  found {len(held_out_codes)} unseen datasets: {held_out_codes}")
    held_out_results = {}
    for code in held_out_codes:
        h5 = find_h5(code)
        if h5 is None:
            continue
        try:
            ds = au.load_dataset(h5)
            features, _ = fl.build_feature_library(ds, h5, random_state=RNG_SEED)
            y = target_pc1_median_smoothed(ds.traces, primary_sm)
            # use the SA-winning subset (skip features that don't exist in this dataset)
            ftrs = [f for f in sa_top_feats if f in features.columns]
            X = features[ftrs].values
            auc = cv_auc(lambda: make_rf(500, 5), X, y, N_BLOCKS)
            held_out_results[code] = auc
            print(f"  {code:18s}  AUC={auc:.3f}" + (f"  (missing {len(sa_top_feats)-len(ftrs)} features)" if len(ftrs) < len(sa_top_feats) else ""))
        except Exception as e:
            print(f"  {code}: failed: {e}")

    valid_aucs = [v for v in held_out_results.values() if v is not None and not np.isnan(v)]
    if valid_aucs:
        print(f"\n  --- HELD-OUT SUMMARY (n={len(valid_aucs)}) ---")
        print(f"  median = {float(np.median(valid_aucs)):.3f}")
        print(f"  min    = {float(np.min(valid_aucs)):.3f}")
        print(f"  max    = {float(np.max(valid_aucs)):.3f}")
        print(f"  mean   = {float(np.mean(valid_aucs)):.3f}")
        print(f"  fraction >0.7: {sum(1 for v in valid_aucs if v > 0.7)/len(valid_aucs):.2f}")
    log_result(
        technique="generalize_to_held_out", model="rf",
        features=sa_top_feats, target_name=target_name,
        per_animal_aucs=held_out_results, elapsed_s=0,
        notes=f"A: SA winner applied to {len(valid_aucs)} unseen datasets",
    )

    # ============================================================
    # B) Leave-one-animal-out
    # ============================================================
    print("\n" + "=" * 60 + "\nB) Leave-one-animal-out (train on 3, test on 1)\n" + "=" * 60)
    for held_out in TRAIN_CODES:
        Xs = []; ys = []; for_eval = None
        for code, d in per_dataset.items():
            X = d["features"][sa_top_feats].values
            y = targets_train[code]
            if code == held_out:
                for_eval = (X, y)
            else:
                Xs.append(X); ys.append(y)
        X_train = np.vstack(Xs); y_train = np.concatenate(ys)
        X_test, y_test = for_eval
        mask_tr = ~np.isnan(X_train).any(axis=1)
        mask_te = ~np.isnan(X_test).any(axis=1)
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_train[mask_tr])
        Xte = sc.transform(X_test[mask_te])
        m = make_rf(500, 5).fit(Xtr, y_train[mask_tr])
        p = m.predict_proba(Xte)[:, 1]
        try:
            auc = roc_auc_score(y_test[mask_te], p)
        except ValueError:
            auc = np.nan
        log_result(
            technique=f"leave_out_{held_out}", model="rf",
            features=sa_top_feats, target_name=target_name,
            per_animal_aucs={held_out: auc}, elapsed_s=0,
            notes="B: trained on other 3, tested on this one",
        )
        print(f"  held out {held_out}: AUC = {auc:.3f}")

    # ============================================================
    # C) Bootstrap CI on the SA winner's per-animal AUC
    # ============================================================
    print("\n" + "=" * 60 + "\nC) Bootstrap CI on training-set CV AUC\n" + "=" * 60)
    rng = np.random.default_rng(RNG_SEED)
    n_boot = 200
    ci_results = {}
    for code, d in per_dataset.items():
        X = d["features"][sa_top_feats].values
        y = targets_train[code]
        mask = ~np.isnan(X).any(axis=1)
        boot_aucs = []
        for b in range(n_boot):
            idx = rng.integers(0, mask.sum(), mask.sum())
            X_b = X[mask][idx]; y_b = y[mask][idx]
            try:
                auc_b = cv_auc(lambda: make_rf(300, 5), X_b, y_b, N_BLOCKS)
                if not np.isnan(auc_b):
                    boot_aucs.append(auc_b)
            except Exception:
                continue
        if boot_aucs:
            lo, med, hi = np.percentile(boot_aucs, [2.5, 50, 97.5])
            print(f"  {code}: median={med:.3f}  95% CI = [{lo:.3f}, {hi:.3f}]")
            ci_results[code] = {"median": float(med), "lo": float(lo), "hi": float(hi)}
    log_result(
        technique="bootstrap_ci_sa_winner", model="rf",
        features=sa_top_feats, target_name=target_name,
        per_animal_aucs={c: ci_results[c]["median"] for c in ci_results},
        elapsed_s=0,
        notes=f"C: bootstrap CI n={n_boot}: {json.dumps(ci_results)}",
    )

    # ============================================================
    # D) Smaller-subset search seeded from SA winner
    # ============================================================
    print("\n" + "=" * 60 + "\nD) Smaller-subset search seeded from SA winner\n" + "=" * 60)
    # Try all subsets of size 5, 6, 7 from SA winner
    for size in (5, 6, 7, 8):
        n_combos = sum(1 for _ in combinations(sa_top_feats, size))
        print(f"  size {size}: {n_combos} combinations")
        best_min = -1.0
        best_sub = None
        best_per = None
        t0 = time.time()
        for combo in combinations(sa_top_feats, size):
            per_a = {}
            for code, d in per_dataset.items():
                X = d["features"][list(combo)].values
                per_a[code] = cv_auc(lambda: make_rf(300, 5), X, targets_train[code], N_BLOCKS)
            v = [x for x in per_a.values() if not np.isnan(x)]
            if not v:
                continue
            m = min(v)
            if m > best_min:
                best_min = m; best_sub = list(combo); best_per = per_a
        elapsed = time.time() - t0
        print(f"    best size-{size}: min={best_min:.3f}  in {elapsed:.0f}s")
        log_result(
            technique=f"smaller_subset_size{size}", model="rf",
            features=best_sub, target_name=target_name,
            per_animal_aucs=best_per, elapsed_s=elapsed,
            notes=f"D: exhaustive subsets of size {size} from SA winner",
        )

    print("\n=== Tier 12 complete ===")
    lb = pd.read_csv(LEADERBOARD).sort_values("min_cv_auc", ascending=False)
    print(f"Best min_cv_auc (training set): {lb['min_cv_auc'].max():.4f}")


if __name__ == "__main__":
    main()
