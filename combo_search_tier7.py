"""
Tier 7: push past 0.716 min CV AUC by

  A. Sweeping neural-target hyperparameters (HMM with n_pcs in {2,4,5,6,7,8},
     PC1-median smoothed at various windows, multi-component PCA-then-HMM).
  B. RF hyperparameter tuning on the best target (n_estimators, max_depth,
     min_samples_leaf).
  C. Stacking: average of L2 logistic and RF probabilities.
  D. Pool-across-animals with animal ID as covariate; logistic + RF.
  E. Triples/quadruples under the new winning target (multipc_hmm_n3).
"""

from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import alignment_utils as au
import feature_library as fl
from combo_search import (
    CODES, DATA_ROOT, LEADERBOARD, N_BLOCKS, RNG_SEED,
    cv_auc, find_h5, get_targets, load_all_datasets,
    log_result, make_l2, make_rf, model_on_full_pool,
    per_animal_univariate_auc, search_pairs, search_triples,
    search_quadruples, target_pc1_median, time_block_splits,
    top_n_by_median,
)


# --------------------------------------------------------------------------
# Target hyperparameter sweep
# --------------------------------------------------------------------------

def target_multipc_hmm(traces, n_pcs):
    Z = PCA(n_components=n_pcs, random_state=RNG_SEED).fit_transform(traces)
    h = GaussianHMM(n_components=2, covariance_type="full",
                    n_iter=200, tol=1e-4, random_state=RNG_SEED).fit(Z)
    return h.predict(Z).astype(int)


def target_pc1_median_smoothed(traces, sm_frames):
    pc1 = PCA(n_components=1, random_state=RNG_SEED).fit_transform(traces)[:, 0]
    if sm_frames > 1:
        pc1 = pd.Series(pc1).rolling(sm_frames, center=True, min_periods=1).mean().values
    return (pc1 > np.median(pc1)).astype(int)


# --------------------------------------------------------------------------
# Stacking classifier
# --------------------------------------------------------------------------

class StackedAvg:
    """Average of L2-logistic and RF probabilities."""

    def __init__(self, random_state=0):
        self.lr = LogisticRegression(C=1.0, class_weight="balanced",
                                     solver="lbfgs", max_iter=500,
                                     random_state=random_state)
        self.rf = RandomForestClassifier(n_estimators=200, max_depth=None,
                                         class_weight="balanced",
                                         random_state=random_state, n_jobs=-1)

    def fit(self, X, y):
        self.lr.fit(X, y)
        self.rf.fit(X, y)
        self.classes_ = self.lr.classes_
        return self

    def predict_proba(self, X):
        p1 = self.lr.predict_proba(X)
        p2 = self.rf.predict_proba(X)
        return (p1 + p2) / 2.0


def make_stack():
    return StackedAvg(random_state=RNG_SEED)


# --------------------------------------------------------------------------
# Pool-across-animals with animal ID as covariate
# --------------------------------------------------------------------------

def cv_auc_pooled(per_dataset, targets, feature_names, model_fn, n_blocks):
    """Pool all animals' data with one-hot animal ID columns.
    CV stratified by animal-block so each fold has data from each animal."""
    Xs = []
    ys = []
    animal_idx = []
    feature_arrays = []
    for ai, (code, d) in enumerate(per_dataset.items()):
        f = d["features"][feature_names].values
        n = len(f)
        animal_one_hot = np.zeros((n, len(per_dataset)))
        animal_one_hot[:, ai] = 1
        X_pooled = np.hstack([f, animal_one_hot])
        Xs.append(X_pooled)
        ys.append(targets[code])
        animal_idx.append(np.full(n, ai))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    aidx = np.concatenate(animal_idx)
    mask = ~np.isnan(X).any(axis=1)
    X, y, aidx = X[mask], y[mask], aidx[mask]

    # Run per-animal block CV: split each animal's frames into n_blocks,
    # then aggregate the kth block of every animal as the test set.
    per_animal_aucs = {code: [] for code in per_dataset}
    for fold in range(n_blocks):
        train_mask = np.zeros(len(y), dtype=bool)
        test_mask = np.zeros(len(y), dtype=bool)
        for ai, code in enumerate(per_dataset.keys()):
            anim_pos = np.where(aidx == ai)[0]
            T = len(anim_pos)
            block = T // n_blocks
            s = fold * block
            e = (fold + 1) * block if fold < n_blocks - 1 else T
            test_idx = anim_pos[s:e]
            train_idx = np.setdiff1d(anim_pos, test_idx)
            test_mask[test_idx] = True
            train_mask[train_idx] = True
        if len(np.unique(y[train_mask])) < 2 or len(np.unique(y[test_mask])) < 2:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[train_mask])
        Xte = sc.transform(X[test_mask])
        m = model_fn()
        m.fit(Xtr, y[train_mask])
        try:
            p = m.predict_proba(Xte)[:, 1]
        except (AttributeError, IndexError):
            p = m.predict(Xte)
        # per-animal AUC inside this fold
        for ai, code in enumerate(per_dataset.keys()):
            anim_in_test = aidx[test_mask] == ai
            if anim_in_test.sum() < 30 or len(np.unique(y[test_mask][anim_in_test])) < 2:
                continue
            try:
                a = roc_auc_score(y[test_mask][anim_in_test], p[anim_in_test])
                per_animal_aucs[code].append(a)
            except ValueError:
                pass
    out = {c: float(np.mean(v)) if v else np.nan for c, v in per_animal_aucs.items()}
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    print("Loading datasets...")
    per_dataset = load_all_datasets()
    print(f"  {list(per_dataset.keys())}")

    # ============================================================
    # A) Sweep neural-target hyperparameters
    # ============================================================
    print("\n" + "=" * 60 + "\nA) Target hyperparameter sweep\n" + "=" * 60)
    target_configs = []
    for n_pcs in (2, 4, 5, 6, 7, 8):
        target_configs.append(
            (f"multipc_hmm_n{n_pcs}", lambda tr, n=n_pcs: target_multipc_hmm(tr, n))
        )
    for sm in (4, 12, 16, 24, 32):
        target_configs.append(
            (f"pc1_median_sm{sm}", lambda tr, s=sm: target_pc1_median_smoothed(tr, s))
        )

    for label, fn in target_configs:
        t0 = time.time()
        try:
            targets = {c: fn(d["ds"].traces) for c, d in per_dataset.items()}
        except Exception as e:
            print(f"  [{label}] target failed: {e}")
            continue
        auc_w = pd.DataFrame({
            code: pd.Series({
                col: (
                    float(max(roc_auc_score(targets[code][m], d["features"][col].values[m]),
                              1 - roc_auc_score(targets[code][m], d["features"][col].values[m])))
                    if (m := ~np.isnan(d["features"][col].values)).sum() >= 50
                       and len(np.unique(targets[code][m])) == 2
                    else np.nan
                )
                for col in d["features"].columns
            })
            for code, d in per_dataset.items()
        })
        top30 = auc_w.median(axis=1).sort_values(ascending=False).head(30).index.tolist()
        per_a = {}
        for code, d in per_dataset.items():
            X = d["features"][top30].values
            per_a[code] = cv_auc(make_rf, X, targets[code], N_BLOCKS)
        log_result(
            technique=f"target_sweep_rf_top30_{label}",
            model="rf", features=top30, target_name=label,
            per_animal_aucs=per_a, elapsed_s=time.time() - t0,
            notes="A: target hyperparameter sweep",
        )
        valid = [v for v in per_a.values() if not np.isnan(v)]
        print(f"  {label:25s} min={min(valid):.3f}, "
              f"med={float(np.median(valid)):.3f} in {time.time()-t0:.1f}s")

    # Pick the best target seen so far for downstream B-E
    lb = pd.read_csv(LEADERBOARD).sort_values("min_cv_auc", ascending=False)
    best_row = lb.iloc[0]
    best_target_name = best_row["neural_target"]
    print(f"\nBest target so far: {best_target_name} (min_cv_auc = {best_row['min_cv_auc']:.3f})")

    # Re-compute the best target's labels once for downstream tasks
    def target_from_name(name):
        if name.startswith("multipc_hmm_n"):
            n = int(name.replace("multipc_hmm_n", ""))
            return lambda tr: target_multipc_hmm(tr, n)
        if name.startswith("pc1_median_sm"):
            s = int(name.replace("pc1_median_sm", ""))
            return lambda tr: target_pc1_median_smoothed(tr, s)
        if name == "neural_hmm_pcs10":
            return lambda tr: au.fit_neural_hmm(tr, n_states=2, n_pcs=10,
                                                random_state=RNG_SEED)[0].astype(int)
        return lambda tr: target_pc1_median_smoothed(tr, 0)

    target_fn = target_from_name(best_target_name)
    targets_best = {c: target_fn(d["ds"].traces) for c, d in per_dataset.items()}
    auc_w_best = pd.DataFrame({
        code: pd.Series({
            col: (
                float(max(roc_auc_score(targets_best[code][m], d["features"][col].values[m]),
                          1 - roc_auc_score(targets_best[code][m], d["features"][col].values[m])))
                if (m := ~np.isnan(d["features"][col].values)).sum() >= 50
                   and len(np.unique(targets_best[code][m])) == 2
                else np.nan
            )
            for col in d["features"].columns
        })
        for code, d in per_dataset.items()
    })
    top30_best = auc_w_best.median(axis=1).sort_values(ascending=False).head(30).index.tolist()
    top50_best = auc_w_best.median(axis=1).sort_values(ascending=False).head(50).index.tolist()

    # ============================================================
    # B) RF hyperparameter tuning
    # ============================================================
    print("\n" + "=" * 60 + "\nB) RF hyperparameter tuning\n" + "=" * 60)
    for n_estimators in (100, 300, 500):
        for max_depth in (None, 5, 10):
            for min_samples_leaf in (1, 5):
                t0 = time.time()
                def model_fn(ne=n_estimators, md=max_depth, ml=min_samples_leaf):
                    return RandomForestClassifier(
                        n_estimators=ne, max_depth=md,
                        min_samples_leaf=ml, class_weight="balanced",
                        random_state=RNG_SEED, n_jobs=-1,
                    )
                per_a = {}
                for code, d in per_dataset.items():
                    X = d["features"][top30_best].values
                    per_a[code] = cv_auc(model_fn, X, targets_best[code], N_BLOCKS)
                log_result(
                    technique=f"rf_tuned_n{n_estimators}_d{max_depth}_l{min_samples_leaf}_top30",
                    model="rf", features=top30_best,
                    target_name=best_target_name,
                    per_animal_aucs=per_a, elapsed_s=time.time() - t0,
                    notes="B: RF hyperparam tune",
                )
                v = [x for x in per_a.values() if not np.isnan(x)]
                print(f"  n={n_estimators} d={max_depth} l={min_samples_leaf}  "
                      f"min={min(v):.3f}, med={float(np.median(v)):.3f}")

    # ============================================================
    # C) Stacking
    # ============================================================
    print("\n" + "=" * 60 + "\nC) Stacking (L2 + RF avg)\n" + "=" * 60)
    t0 = time.time()
    per_a = {}
    for code, d in per_dataset.items():
        X = d["features"][top30_best].values
        per_a[code] = cv_auc(make_stack, X, targets_best[code], N_BLOCKS)
    log_result(
        technique="stack_l2_rf_avg_top30", model="stack",
        features=top30_best, target_name=best_target_name,
        per_animal_aucs=per_a, elapsed_s=time.time() - t0,
        notes="C: stacking L2 + RF",
    )
    v = [x for x in per_a.values() if not np.isnan(x)]
    print(f"  stack top30 → min={min(v):.3f}, med={float(np.median(v)):.3f}")

    # ============================================================
    # D) Pool across animals
    # ============================================================
    print("\n" + "=" * 60 + "\nD) Pool-across-animals + animal-ID covariate\n" + "=" * 60)
    for ftrs, label in [(top30_best, "top30"), (top50_best, "top50")]:
        for model_fn, mn in [(make_l2, "l2"), (make_rf, "rf"),
                              (make_stack, "stack")]:
            t0 = time.time()
            per_a = cv_auc_pooled(per_dataset, targets_best, ftrs,
                                  model_fn, N_BLOCKS)
            log_result(
                technique=f"pooled_{mn}_{label}", model=mn,
                features=ftrs, target_name=best_target_name,
                per_animal_aucs=per_a, elapsed_s=time.time() - t0,
                notes="D: pool with animal ID covariate",
            )
            v = [x for x in per_a.values() if not np.isnan(x)]
            print(f"  pooled {mn} {label}  min={min(v):.3f}, med={float(np.median(v)):.3f}")

    # ============================================================
    # E) Triples/quadruples under best target
    # ============================================================
    print("\n" + "=" * 60 + "\nE) Triples/quadruples under best target\n" + "=" * 60)
    search_triples(per_dataset, targets_best, best_target_name,
                   top30_best, "l2", make_l2,
                   technique_name=f"triples_l2_top30_target_{best_target_name}")
    search_triples(per_dataset, targets_best, best_target_name,
                   top30_best, "rf", make_rf,
                   technique_name=f"triples_rf_top30_target_{best_target_name}")
    search_quadruples(per_dataset, targets_best, best_target_name,
                      top30_best[:20], "l2", make_l2,
                      technique_name=f"quadruples_l2_top20_target_{best_target_name}")

    print("\n\n=== Tier 7 complete ===")


if __name__ == "__main__":
    main()
