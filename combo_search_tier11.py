"""
Tier 11:

  A. Longer SA with multiple chains and different RNG seeds; explore deeper.
  B. SA with a wider feature pool (top-150).
  C. SA with GBM and stacking instead of just RF.
  D. Verify the SA winner by re-evaluating with multiple CV configurations
     (3-fold, 5-fold, 7-fold time-blocked) and reporting variability.
  E. Stack the SA-best subset under multiple model families.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import alignment_utils as au
import feature_library as fl
from combo_search import (
    LEADERBOARD, N_BLOCKS, RNG_SEED,
    cv_auc, load_all_datasets, log_result,
)
from combo_search_tier7 import target_pc1_median_smoothed
from combo_search_tier8 import median_auc_ranking, auc_per_feature
from combo_search_tier10 import StackedAvg3


def make_rf(n_estimators=300, max_depth=5):
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=1, class_weight="balanced",
        random_state=RNG_SEED, n_jobs=-1,
    )


def evaluate_subset(per_dataset, targets, subset, model_fn, n_blocks=N_BLOCKS):
    per_a = {}
    for code, d in per_dataset.items():
        X = d["features"][subset].values
        per_a[code] = cv_auc(model_fn, X, targets[code], n_blocks)
    v = [x for x in per_a.values() if not np.isnan(x)]
    if not v:
        return -1.0, -1.0, per_a
    return float(np.min(v)), float(np.median(v)), per_a


def sa_search(per_dataset, targets, pool, init_size=12, n_iter=500,
              start_temp=0.05, model_fn=lambda: make_rf(300, 5),
              random_state=0, target_name="pc1_median_sm4",
              technique_label="sa_v2"):
    rng = np.random.default_rng(random_state)

    def init():
        return list(rng.choice(pool, size=init_size, replace=False))

    def neighbor(subset):
        s = list(subset)
        move_options = [0, 1, 2] if len(s) > 5 else [0, 1]
        move = move_options[int(rng.integers(len(move_options)))]
        if move == 0:  # swap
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

    cur = init()
    cur_min, cur_med, cur_per_a = evaluate_subset(per_dataset, targets, cur, model_fn)
    best_min = cur_min; best_subset = cur; best_per_a = cur_per_a
    temp = start_temp
    accepted = 0
    t0 = time.time()
    for it in range(n_iter):
        new_subset = neighbor(cur)
        new_min, _, new_per_a = evaluate_subset(per_dataset, targets, new_subset, model_fn)
        d_min = new_min - cur_min
        if d_min > 0 or rng.random() < np.exp(d_min / max(temp, 1e-6)):
            cur = new_subset; cur_min = new_min
            cur_per_a = new_per_a; accepted += 1
            if cur_min > best_min:
                best_min = cur_min; best_subset = cur; best_per_a = cur_per_a
        temp *= 0.99
    elapsed = time.time() - t0
    print(f"  {technique_label} (seed={random_state}): {accepted} accepts in {n_iter}; "
          f"best min = {best_min:.4f} (size={len(best_subset)}, {elapsed:.0f}s)")
    log_result(
        technique=technique_label, model="rf",
        features=best_subset, target_name=target_name,
        per_animal_aucs=best_per_a, elapsed_s=elapsed,
        notes=f"chain seed={random_state}, n_iter={n_iter}, init_size={init_size}",
    )
    return best_min, best_subset, best_per_a


def main():
    print("Loading datasets...")
    per_dataset = load_all_datasets()

    primary_target_sm = 4
    targets = {c: target_pc1_median_smoothed(d["ds"].traces, primary_target_sm)
               for c, d in per_dataset.items()}
    target_name = f"pc1_median_sm{primary_target_sm}"
    ranking = median_auc_ranking(per_dataset, targets)
    top50 = ranking.head(50).index.tolist()
    top100 = ranking.head(100).index.tolist()
    top150 = ranking.head(150).index.tolist()

    # ============================================================
    # A) Multi-chain SA on top-100
    # ============================================================
    print("\n" + "=" * 60 + "\nA) Multi-chain SA (top-100, RF)\n" + "=" * 60)
    chain_results = []
    for seed in (1, 2, 3, 4, 5):
        m, sub, pa = sa_search(
            per_dataset, targets, top100,
            init_size=12, n_iter=500, start_temp=0.05,
            model_fn=lambda: make_rf(300, 5),
            random_state=seed, target_name=target_name,
            technique_label="sa_multichain_top100",
        )
        chain_results.append((m, sub, pa, seed))
    chain_results.sort(reverse=True)
    best_a = chain_results[0]
    print(f"  Best across chains: min={best_a[0]:.4f} (seed={best_a[3]}, size={len(best_a[1])})")

    # ============================================================
    # B) Multi-chain SA on top-150 (wider pool)
    # ============================================================
    print("\n" + "=" * 60 + "\nB) Multi-chain SA (top-150)\n" + "=" * 60)
    for seed in (10, 11, 12):
        sa_search(per_dataset, targets, top150,
                  init_size=14, n_iter=500, start_temp=0.05,
                  model_fn=lambda: make_rf(300, 5),
                  random_state=seed, target_name=target_name,
                  technique_label="sa_multichain_top150")

    # ============================================================
    # C) SA with GBM and Stack
    # ============================================================
    print("\n" + "=" * 60 + "\nC) SA with GBM and stacking\n" + "=" * 60)
    for seed in (20, 21):
        sa_search(per_dataset, targets, top100,
                  init_size=12, n_iter=200, start_temp=0.05,
                  model_fn=lambda: GradientBoostingClassifier(
                      n_estimators=200, max_depth=3, learning_rate=0.05,
                      random_state=RNG_SEED),
                  random_state=seed, target_name=target_name,
                  technique_label="sa_gbm_top100")
    for seed in (30, 31):
        sa_search(per_dataset, targets, top100,
                  init_size=12, n_iter=150, start_temp=0.05,
                  model_fn=lambda: StackedAvg3(RNG_SEED),
                  random_state=seed, target_name=target_name,
                  technique_label="sa_stack3_top100")

    # ============================================================
    # D) Verify SA winners with multiple CV configurations
    # ============================================================
    print("\n" + "=" * 60 + "\nD) Verify winners with multiple CV folds\n" + "=" * 60)
    lb = pd.read_csv(LEADERBOARD).sort_values("min_cv_auc", ascending=False)
    top_winners = lb.head(5)
    for _, w in top_winners.iterrows():
        feats = json.loads(w["features"])
        for n_blocks in (3, 5, 7):
            t0 = time.time()
            per_a = {}
            for code, d in per_dataset.items():
                X = d["features"][feats].values
                per_a[code] = cv_auc(lambda: make_rf(500, 5), X, targets[code], n_blocks)
            v = [x for x in per_a.values() if not np.isnan(x)]
            log_result(
                technique=f"verify_cv{n_blocks}_{w['technique'][:20]}",
                model="rf", features=feats, target_name=target_name,
                per_animal_aucs=per_a, elapsed_s=time.time() - t0,
                notes=f"D: re-CV winner {w['technique']} (orig min={w['min_cv_auc']:.3f})",
            )
            print(f"  {w['technique'][:30]:30s} cv={n_blocks}-fold  min={min(v):.3f}, med={float(np.median(v)):.3f}")

    # ============================================================
    # E) Stack3 on the current SA-best subset
    # ============================================================
    print("\n" + "=" * 60 + "\nE) Stack3 on SA-best\n" + "=" * 60)
    lb = pd.read_csv(LEADERBOARD).sort_values("min_cv_auc", ascending=False)
    best_feats = json.loads(lb.iloc[0]["features"])
    print(f"  using SA-best subset (size={len(best_feats)})")
    t0 = time.time()
    per_a = {}
    for code, d in per_dataset.items():
        X = d["features"][best_feats].values
        per_a[code] = cv_auc(lambda: StackedAvg3(RNG_SEED), X, targets[code], N_BLOCKS)
    log_result(
        technique="stack3_on_sa_best", model="l2+rf+gbm",
        features=best_feats, target_name=target_name,
        per_animal_aucs=per_a, elapsed_s=time.time() - t0,
        notes="E: stacking on best SA subset",
    )
    v = [x for x in per_a.values() if not np.isnan(x)]
    print(f"  stack3 SA-best  min={min(v):.3f}, med={float(np.median(v)):.3f}")

    print("\n=== Tier 11 complete ===")
    lb = pd.read_csv(LEADERBOARD).sort_values("min_cv_auc", ascending=False)
    print(f"Best min_cv_auc to date: {lb['min_cv_auc'].max():.4f}")


if __name__ == "__main__":
    main()
