"""
Tier 9: probe the apparent ceiling at min CV AUC ~0.73 in animals
2025-09-18-01 and 2025-10-15-02.

  A. Per-animal "best achievable" probe: for each animal independently, scan
     many model configs and feature sets and report the BEST CV AUC. If the
     limiting animals top out at the same number regardless of approach, the
     ceiling is real (data-driven), not a modeling failure.
  B. Alternative target axes: PC2-median, PC3-median, 3-state HMM with each
     state-vs-rest binarization, multi-PC HMM with n_pcs in {4, 5}.
  C. Engineered features: top-15 features × top-15 features, all products
     and ratios (~225 each), then refit RF.
  D. Random feature subset search: sample 1000 random subsets of size 5-15
     from top-50, evaluate RF, log best by min AUC.
  E. SVM with linear and polynomial kernels.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

import alignment_utils as au
import feature_library as fl
from combo_search import (
    CODES, LEADERBOARD, N_BLOCKS, RNG_SEED,
    cv_auc, load_all_datasets, log_result,
)
from combo_search_tier7 import target_pc1_median_smoothed
from combo_search_tier8 import (
    auc_per_feature, make_rf, median_auc_ranking,
)


def main():
    print("Loading datasets...")
    per_dataset = load_all_datasets()
    print(f"  {list(per_dataset.keys())}")

    # Use winning target as the primary reference
    primary_target_sm = 4
    targets_primary = {c: target_pc1_median_smoothed(d["ds"].traces, primary_target_sm)
                       for c, d in per_dataset.items()}
    primary_target_name = f"pc1_median_sm{primary_target_sm}"
    ranking_primary = median_auc_ranking(per_dataset, targets_primary)
    top30 = ranking_primary.head(30).index.tolist()
    top50 = ranking_primary.head(50).index.tolist()

    # ============================================================
    # A) Per-animal best achievable
    # ============================================================
    print("\n" + "=" * 60 + "\nA) Per-animal best achievable\n" + "=" * 60)
    rng = np.random.default_rng(RNG_SEED)
    model_configs = []
    for n in (300, 500):
        for d in (3, 5, 7):
            model_configs.append((f"rf_n{n}_d{d}",
                                   lambda n=n, d=d: RandomForestClassifier(
                                       n_estimators=n, max_depth=d,
                                       class_weight="balanced",
                                       random_state=RNG_SEED, n_jobs=-1)))
    model_configs.append(("gbm_n200_d3",
                           lambda: GradientBoostingClassifier(
                               n_estimators=200, max_depth=3, learning_rate=0.05,
                               random_state=RNG_SEED)))
    model_configs.append(("l2", lambda: LogisticRegression(
        C=1.0, class_weight="balanced", solver="lbfgs",
        max_iter=500, random_state=RNG_SEED)))

    # For each animal, scan models × feature sizes; report MAX
    feature_sizes = [5, 10, 15, 20, 30, 50]
    per_animal_max = {}
    for code, d in per_dataset.items():
        ranking_animal = auc_per_feature(d["features"], targets_primary[code])
        sorted_feats = ranking_animal.sort_values(ascending=False).index.tolist()
        best = -1.0; best_cfg = None
        for k in feature_sizes:
            ftrs = sorted_feats[:k]
            X = d["features"][ftrs].values
            for mn, mfn in model_configs:
                auc = cv_auc(mfn, X, targets_primary[code], N_BLOCKS)
                if not np.isnan(auc) and auc > best:
                    best = auc; best_cfg = (mn, k)
        per_animal_max[code] = (best, best_cfg)
        print(f"  {code}: max CV AUC = {best:.3f}  ({best_cfg})")
    log_result(
        technique="per_animal_ceiling_probe", model="varied",
        features=top30, target_name=primary_target_name,
        per_animal_aucs={c: per_animal_max[c][0] for c in per_animal_max},
        elapsed_s=0,
        notes="A: per-animal best across model configs and feature sizes "
              f"({json.dumps({c: per_animal_max[c][1] for c in per_animal_max})})",
    )

    # ============================================================
    # B) Alternative target axes
    # ============================================================
    print("\n" + "=" * 60 + "\nB) Alternative target axes\n" + "=" * 60)
    def target_pc_median(traces, idx, sm=0):
        Z = PCA(n_components=idx + 1, random_state=RNG_SEED).fit_transform(traces)[:, idx]
        if sm > 1:
            Z = pd.Series(Z).rolling(sm, center=True, min_periods=1).mean().values
        return (Z > np.median(Z)).astype(int)

    def target_3state_hmm(traces, target_state):
        Z = PCA(n_components=5, random_state=RNG_SEED).fit_transform(traces)
        h = GaussianHMM(n_components=3, covariance_type="full",
                        n_iter=200, tol=1e-4, random_state=RNG_SEED).fit(Z)
        s = h.predict(Z)
        return (s == target_state).astype(int)

    alt_targets = [
        ("pc2_median", lambda tr: target_pc_median(tr, 1)),
        ("pc2_median_sm4", lambda tr: target_pc_median(tr, 1, 4)),
        ("pc3_median", lambda tr: target_pc_median(tr, 2)),
        ("pc3_median_sm4", lambda tr: target_pc_median(tr, 2, 4)),
        ("hmm3_state0_vs_rest", lambda tr: target_3state_hmm(tr, 0)),
        ("hmm3_state1_vs_rest", lambda tr: target_3state_hmm(tr, 1)),
        ("hmm3_state2_vs_rest", lambda tr: target_3state_hmm(tr, 2)),
    ]
    for tname, tfn in alt_targets:
        t0 = time.time()
        try:
            tgts = {c: tfn(d["ds"].traces) for c, d in per_dataset.items()}
        except Exception as e:
            print(f"  [{tname}] target failed: {e}")
            continue
        balance = {c: float(np.mean(tgts[c] == 1)) for c in tgts}
        # Build ranking and top-30 under this target
        ranking = median_auc_ranking(per_dataset, tgts)
        top30_t = ranking.head(30).index.tolist()
        per_a = {}
        for code, d in per_dataset.items():
            X = d["features"][top30_t].values
            per_a[code] = cv_auc(lambda: make_rf(500, 5, 1), X, tgts[code], N_BLOCKS)
        log_result(
            technique=f"alt_target_rf_top30_{tname}", model="rf",
            features=top30_t, target_name=tname,
            per_animal_aucs=per_a, elapsed_s=time.time() - t0,
            notes=f"B: balance {json.dumps({c: round(b, 2) for c, b in balance.items()})}",
        )
        v = [x for x in per_a.values() if not np.isnan(x)]
        print(f"  {tname:25s} min={min(v):.3f}, med={float(np.median(v)):.3f}, "
              f"balance={[round(balance[c], 2) for c in per_dataset]}")

    # ============================================================
    # C) Engineered second-order features
    # ============================================================
    print("\n" + "=" * 60 + "\nC) Engineered second-order features (products, ratios)\n" + "=" * 60)
    top15 = ranking_primary.head(15).index.tolist()
    # Build per-dataset engineered features
    for code, d in per_dataset.items():
        eng = {}
        for i, f1 in enumerate(top15):
            for f2 in top15[i+1:]:
                eng[f"{f1}__x__{f2}"] = d["features"][f1].values * d["features"][f2].values
        d["eng"] = pd.DataFrame(eng, index=d["features"].index)

    eng_ranking = pd.DataFrame({
        code: auc_per_feature(d["eng"], targets_primary[code])
        for code, d in per_dataset.items()
    })
    top30_eng_combined = (
        pd.concat([eng_ranking.median(axis=1), ranking_primary.head(50)])
        .sort_values(ascending=False).head(30).index.tolist()
    )
    # join eng to features for retrieval
    for code, d in per_dataset.items():
        d["all"] = pd.concat([d["features"], d["eng"]], axis=1)

    t0 = time.time()
    per_a = {}
    for code, d in per_dataset.items():
        ftrs = [f for f in top30_eng_combined if f in d["all"].columns]
        X = d["all"][ftrs].values
        per_a[code] = cv_auc(lambda: make_rf(500, 5, 1), X, targets_primary[code], N_BLOCKS)
    log_result(
        technique="eng_top30_rf", model="rf",
        features=top30_eng_combined, target_name=primary_target_name,
        per_animal_aucs=per_a, elapsed_s=time.time() - t0,
        notes="C: engineered products of top-15 + originals, RF on top-30 by median AUC",
    )
    v = [x for x in per_a.values() if not np.isnan(x)]
    print(f"  eng top30  min={min(v):.3f}, med={float(np.median(v)):.3f}")

    # ============================================================
    # D) Random subset search
    # ============================================================
    print("\n" + "=" * 60 + "\nD) Random feature subset search\n" + "=" * 60)
    n_trials = 500
    best_so_far = -1.0
    best_subset = None
    best_per_a = None
    t0 = time.time()
    for trial in range(n_trials):
        size = int(rng.integers(5, 16))
        subset = list(rng.choice(top50, size=size, replace=False))
        per_a = {}
        for code, d in per_dataset.items():
            X = d["features"][subset].values
            per_a[code] = cv_auc(lambda: make_rf(300, 5, 1), X, targets_primary[code], N_BLOCKS)
        v = [x for x in per_a.values() if not np.isnan(x)]
        if not v:
            continue
        mn = float(np.min(v))
        if mn > best_so_far:
            best_so_far = mn
            best_subset = subset
            best_per_a = per_a
    elapsed = time.time() - t0
    print(f"  best random subset: min={best_so_far:.3f}  size={len(best_subset)} "
          f"({elapsed:.1f}s)")
    log_result(
        technique="random_subset_rf_top50", model="rf",
        features=best_subset, target_name=primary_target_name,
        per_animal_aucs=best_per_a, elapsed_s=elapsed,
        notes=f"D: best of {n_trials} random subsets",
    )

    # ============================================================
    # E) SVM variations
    # ============================================================
    print("\n" + "=" * 60 + "\nE) SVM variations\n" + "=" * 60)
    for kernel in ("linear", "poly"):
        for C in (0.1, 1.0, 10.0):
            t0 = time.time()
            def model_fn(k=kernel, c=C):
                return SVC(C=c, kernel=k, degree=3, gamma="scale",
                           class_weight="balanced", probability=True,
                           random_state=RNG_SEED)
            per_a = {}
            for code, d in per_dataset.items():
                X = d["features"][top30].values
                per_a[code] = cv_auc(model_fn, X, targets_primary[code], N_BLOCKS)
            log_result(
                technique=f"svm_{kernel}_C{C}_top30", model=f"svm_{kernel}",
                features=top30, target_name=primary_target_name,
                per_animal_aucs=per_a, elapsed_s=time.time() - t0,
                notes="E: SVM variations",
            )
            v = [x for x in per_a.values() if not np.isnan(x)]
            print(f"  svm-{kernel} C={C}  min={min(v):.3f}, med={float(np.median(v)):.3f}")

    print("\n=== Tier 9 complete ===")
    lb = pd.read_csv(LEADERBOARD).sort_values("min_cv_auc", ascending=False)
    print(f"Best min_cv_auc to date: {lb['min_cv_auc'].max():.4f}")


if __name__ == "__main__":
    main()
