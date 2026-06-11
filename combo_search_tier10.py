"""
Tier 10:

  A. Simulated annealing over feature subsets + RF hyperparams; directly
     optimizes the min CV AUC across the 4 animals.
  B. 3-fold time-block CV (larger blocks; less autocorrelation noise).
  C. Per-animal best target probe (which target gives highest per-animal AUC
     for *each* animal? helps decide if the cross-animal target compromise
     is the binding constraint).
  D. Diverse stacking: average of L2 + RF + GBM probabilities.
  E. Dominant-ensemble (K=3 argmax) one-vs-rest binary targets.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import alignment_utils as au
import feature_library as fl
from combo_search import (
    CODES, LEADERBOARD, N_BLOCKS, RNG_SEED,
    cv_auc, load_all_datasets, log_result, time_block_splits,
)
from combo_search_tier7 import target_pc1_median_smoothed
from combo_search_tier8 import auc_per_feature, make_rf, median_auc_ranking


# --------------------------------------------------------------------------
# Stacking with diverse base learners
# --------------------------------------------------------------------------

class StackedAvg3:
    """Average of L2, RF, GBM probabilities."""

    def __init__(self, random_state=0):
        self.lr = LogisticRegression(C=1.0, class_weight="balanced",
                                     solver="lbfgs", max_iter=500,
                                     random_state=random_state)
        self.rf = RandomForestClassifier(n_estimators=300, max_depth=5,
                                         class_weight="balanced",
                                         random_state=random_state, n_jobs=-1)
        self.gbm = GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                               learning_rate=0.05,
                                               random_state=random_state)

    def fit(self, X, y):
        self.lr.fit(X, y)
        self.rf.fit(X, y)
        self.gbm.fit(X, y)
        self.classes_ = self.lr.classes_
        return self

    def predict_proba(self, X):
        return (self.lr.predict_proba(X) + self.rf.predict_proba(X)
                + self.gbm.predict_proba(X)) / 3.0


# --------------------------------------------------------------------------

def evaluate_subset(per_dataset, targets, subset, model_fn, n_blocks):
    """Returns (min, median, per_animal) AUC across the 4 animals."""
    per_a = {}
    for code, d in per_dataset.items():
        X = d["features"][subset].values
        per_a[code] = cv_auc(model_fn, X, targets[code], n_blocks)
    v = [x for x in per_a.values() if not np.isnan(x)]
    if not v:
        return -1.0, -1.0, per_a
    return float(np.min(v)), float(np.median(v)), per_a


def main():
    print("Loading datasets...")
    per_dataset = load_all_datasets()
    print(f"  {list(per_dataset.keys())}")

    primary_target_sm = 4
    targets_primary = {c: target_pc1_median_smoothed(d["ds"].traces, primary_target_sm)
                       for c, d in per_dataset.items()}
    primary_target_name = f"pc1_median_sm{primary_target_sm}"
    ranking = median_auc_ranking(per_dataset, targets_primary)
    top50 = ranking.head(50).index.tolist()
    top100 = ranking.head(100).index.tolist()

    # ============================================================
    # A) Simulated annealing on subset + RF depth
    # ============================================================
    print("\n" + "=" * 60 + "\nA) Simulated annealing over subsets\n" + "=" * 60)
    rng = np.random.default_rng(RNG_SEED)
    pool = top100  # candidate features

    def sample_initial():
        return list(rng.choice(top50, size=12, replace=False))

    def neighbor(subset):
        # toggle one feature: either swap one in for one out, or add, or drop
        s = list(subset)
        move = rng.integers(3) if len(s) > 5 else rng.integers(2)
        if move == 0:  # swap
            if len(s) == 0:
                return s + [rng.choice(pool)]
            out = s[int(rng.integers(len(s)))]
            candidates = [f for f in pool if f not in s]
            if not candidates:
                return s
            in_ = rng.choice(candidates)
            s.remove(out); s.append(in_)
        elif move == 1:  # add
            candidates = [f for f in pool if f not in s]
            if candidates and len(s) < 25:
                s.append(rng.choice(candidates))
        else:  # drop
            if len(s) > 4:
                s.pop(int(rng.integers(len(s))))
        return s

    cur = sample_initial()
    cur_min, cur_med, cur_per_a = evaluate_subset(
        per_dataset, targets_primary, cur,
        lambda: make_rf(300, 5, 1), N_BLOCKS
    )
    best_min = cur_min
    best_subset = cur
    best_per_a = cur_per_a
    n_iter = 200
    temp = 0.05
    t0 = time.time()
    accepted = 0
    for it in range(n_iter):
        new_subset = neighbor(cur)
        new_min, new_med, new_per_a = evaluate_subset(
            per_dataset, targets_primary, new_subset,
            lambda: make_rf(300, 5, 1), N_BLOCKS
        )
        d_min = new_min - cur_min
        if d_min > 0 or rng.random() < np.exp(d_min / temp):
            cur = new_subset; cur_min = new_min; cur_med = new_med
            cur_per_a = new_per_a
            accepted += 1
            if cur_min > best_min:
                best_min = cur_min; best_subset = cur; best_per_a = cur_per_a
                print(f"  iter {it}: NEW BEST min={best_min:.3f}  size={len(best_subset)}")
        temp *= 0.99
    elapsed = time.time() - t0
    print(f"  SA done: {accepted} accepted, best min={best_min:.3f} ({elapsed:.1f}s)")
    log_result(
        technique="sa_search_rf_top100", model="rf",
        features=best_subset, target_name=primary_target_name,
        per_animal_aucs=best_per_a, elapsed_s=elapsed,
        notes=f"A: SA over subsets, {n_iter} iters",
    )

    # ============================================================
    # B) 3-fold time-block CV (larger blocks)
    # ============================================================
    print("\n" + "=" * 60 + "\nB) 3-fold time-block CV (larger blocks)\n" + "=" * 60)
    top30 = ranking.head(30).index.tolist()
    t0 = time.time()
    per_a = {}
    for code, d in per_dataset.items():
        X = d["features"][top30].values
        per_a[code] = cv_auc(lambda: make_rf(500, 5, 1), X, targets_primary[code], 3)
    log_result(
        technique="rf_top30_3fold_cv", model="rf",
        features=top30, target_name=primary_target_name,
        per_animal_aucs=per_a, elapsed_s=time.time() - t0,
        notes="B: 3-fold instead of 5-fold time-block CV",
    )
    v = [x for x in per_a.values() if not np.isnan(x)]
    print(f"  rf 3-fold top30  min={min(v):.3f}, med={float(np.median(v)):.3f}")

    # ============================================================
    # C) Per-animal optimal target probe
    # ============================================================
    print("\n" + "=" * 60 + "\nC) Per-animal optimal target probe\n" + "=" * 60)
    candidate_targets = []
    for sm in (0, 2, 4, 6, 8, 12):
        candidate_targets.append((f"pc1_median_sm{sm}",
                                   lambda tr, s=sm: target_pc1_median_smoothed(tr, s)))
    # PC2, PC3 median
    def target_pc_median(traces, idx, sm=0):
        Z = PCA(n_components=idx + 1, random_state=RNG_SEED).fit_transform(traces)[:, idx]
        if sm > 1:
            Z = pd.Series(Z).rolling(sm, center=True, min_periods=1).mean().values
        return (Z > np.median(Z)).astype(int)
    candidate_targets.append(("pc2_median_sm4", lambda tr: target_pc_median(tr, 1, 4)))
    candidate_targets.append(("pc3_median_sm4", lambda tr: target_pc_median(tr, 2, 4)))

    # neural HMM with multiple PC counts
    def target_multipc_hmm(traces, n_pcs):
        Z = PCA(n_components=n_pcs, random_state=RNG_SEED).fit_transform(traces)
        h = GaussianHMM(n_components=2, covariance_type="full",
                        n_iter=200, tol=1e-4, random_state=RNG_SEED).fit(Z)
        return h.predict(Z).astype(int)
    for n in (3, 5, 8):
        candidate_targets.append((f"multipc_hmm_n{n}",
                                  lambda tr, n=n: target_multipc_hmm(tr, n)))

    per_animal_best = {}
    for code, d in per_dataset.items():
        best = (-1.0, None)
        for tname, tfn in candidate_targets:
            try:
                y = tfn(d["ds"].traces)
            except Exception:
                continue
            if len(np.unique(y)) < 2:
                continue
            # rank features for THIS target on THIS animal (whole-data univariate)
            r = auc_per_feature(d["features"], y)
            top30_local = r.sort_values(ascending=False).head(30).index.tolist()
            X = d["features"][top30_local].values
            auc = cv_auc(lambda: make_rf(500, 5, 1), X, y, N_BLOCKS)
            if not np.isnan(auc) and auc > best[0]:
                best = (auc, tname)
        per_animal_best[code] = best
        print(f"  {code}: best target = {best[1]}, CV AUC = {best[0]:.3f}")
    log_result(
        technique="per_animal_best_target", model="rf",
        features=top30, target_name="per_animal_specific",
        per_animal_aucs={c: per_animal_best[c][0] for c in per_animal_best},
        elapsed_s=0,
        notes=f"C: best target per animal: "
              f"{json.dumps({c: per_animal_best[c][1] for c in per_animal_best})}",
    )

    # ============================================================
    # D) 3-way stacking (L2 + RF + GBM)
    # ============================================================
    print("\n" + "=" * 60 + "\nD) 3-way stacking on top30 + SA-best subset\n" + "=" * 60)
    for fname, ftrs in [("top30", top30), ("sa_best", best_subset)]:
        t0 = time.time()
        per_a = {}
        for code, d in per_dataset.items():
            X = d["features"][ftrs].values
            per_a[code] = cv_auc(lambda: StackedAvg3(RNG_SEED),
                                  X, targets_primary[code], N_BLOCKS)
        log_result(
            technique=f"stack3_{fname}", model="l2+rf+gbm",
            features=ftrs, target_name=primary_target_name,
            per_animal_aucs=per_a, elapsed_s=time.time() - t0,
            notes="D: 3-way stacking",
        )
        v = [x for x in per_a.values() if not np.isnan(x)]
        print(f"  stack3 {fname}  min={min(v):.3f}, med={float(np.median(v)):.3f}")

    # ============================================================
    # E) Dominant ensemble (K=3) one-vs-rest binary targets
    # ============================================================
    print("\n" + "=" * 60 + "\nE) K=3 dominant ensemble targets\n" + "=" * 60)
    for code, d in per_dataset.items():
        labels = au.cluster_neurons(d["ds"].traces, K=3, random_state=RNG_SEED)
        cmeans = au.cluster_mean_traces(d["ds"].traces, labels)
        dominant = np.argmax(cmeans, axis=1)
        d["dominant"] = dominant

    for k in (0, 1, 2):
        targets = {c: (d["dominant"] == k).astype(int) for c, d in per_dataset.items()}
        balance = {c: float(np.mean(t == 1)) for c, t in targets.items()}
        # rank features
        r = median_auc_ranking(per_dataset, targets)
        top30_k = r.head(30).index.tolist()
        t0 = time.time()
        per_a = {}
        for code, d in per_dataset.items():
            X = d["features"][top30_k].values
            per_a[code] = cv_auc(lambda: make_rf(500, 5, 1), X, targets[code], N_BLOCKS)
        log_result(
            technique=f"dominant_ensemble_k{k}_vs_rest_rf_top30", model="rf",
            features=top30_k, target_name=f"dominant_ens_k{k}_vs_rest",
            per_animal_aucs=per_a, elapsed_s=time.time() - t0,
            notes=f"E: balance per animal {json.dumps({c: round(b, 2) for c, b in balance.items()})}",
        )
        v = [x for x in per_a.values() if not np.isnan(x)]
        print(f"  dominant_ensemble k={k} vs rest  min={min(v):.3f}, med={float(np.median(v)):.3f}, balance={list(balance.values())}")

    print("\n=== Tier 10 complete ===")
    lb = pd.read_csv(LEADERBOARD).sort_values("min_cv_auc", ascending=False)
    print(f"Best min_cv_auc to date: {lb['min_cv_auc'].max():.4f}")
    print("\nTop 8 distinct techniques (max per technique):")
    print(lb.groupby('technique')['min_cv_auc'].max().sort_values(ascending=False).head(8).to_string())


if __name__ == "__main__":
    main()
