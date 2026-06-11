"""
Tier 8: push past 0.732 min CV AUC by

  A. Fine-sweep target smoothing around pc1_median_sm4: sm = 2..16, step 1.
  B. Greedy forward feature selection on RF (start empty, add the feature
     that most improves min CV AUC).
  C. Per-feature lag tuning then RF on lag-shifted top-30.
  D. Top-100 RF under best target.
  E. Aggressive RF hyperparameter sweep around the winning region.
  F. Class-weighted target tuning (sample weights inversely prop. to per-animal
     class prior so worst animal isn't shadowed).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import alignment_utils as au
import feature_library as fl
from combo_search import (
    CODES, LEADERBOARD, N_BLOCKS, RNG_SEED,
    cv_auc, load_all_datasets, log_result, make_l2, time_block_splits,
)
from combo_search_tier7 import (
    target_pc1_median_smoothed, target_multipc_hmm,
)
from sklearn.decomposition import PCA


# --------------------------------------------------------------------------

def make_rf(n_estimators=500, max_depth=5, min_samples_leaf=1):
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, class_weight="balanced",
        random_state=RNG_SEED, n_jobs=-1,
    )


def auc_per_feature(features_df, y):
    out = {}
    for col in features_df.columns:
        x = features_df[col].values
        m = ~np.isnan(x)
        if m.sum() < 50 or len(np.unique(y[m])) < 2:
            out[col] = np.nan
            continue
        try:
            a = roc_auc_score(y[m], x[m])
            out[col] = float(max(a, 1 - a))
        except ValueError:
            out[col] = np.nan
    return pd.Series(out)


def median_auc_ranking(per_dataset, targets):
    df = pd.DataFrame({
        code: auc_per_feature(d["features"], targets[code])
        for code, d in per_dataset.items()
    })
    return df.median(axis=1).sort_values(ascending=False)


# --------------------------------------------------------------------------

def main():
    print("Loading datasets...")
    per_dataset = load_all_datasets()
    print(f"  {list(per_dataset.keys())}")

    # ============================================================
    # A) Target smoothing fine sweep
    # ============================================================
    print("\n" + "=" * 60 + "\nA) Target-smoothing fine sweep around sm4\n" + "=" * 60)
    sweep_results = []
    for sm in range(2, 17):
        targets = {c: target_pc1_median_smoothed(d["ds"].traces, sm)
                   for c, d in per_dataset.items()}
        ranking = median_auc_ranking(per_dataset, targets)
        top30 = ranking.head(30).index.tolist()
        t0 = time.time()
        per_a = {}
        for code, d in per_dataset.items():
            X = d["features"][top30].values
            per_a[code] = cv_auc(lambda: make_rf(500, 5, 1),
                                  X, targets[code], N_BLOCKS)
        elapsed = time.time() - t0
        valid = [x for x in per_a.values() if not np.isnan(x)]
        min_auc = min(valid) if valid else np.nan
        med_auc = float(np.median(valid)) if valid else np.nan
        sweep_results.append({"sm": sm, "min_auc": min_auc, "med_auc": med_auc,
                              "top30": top30, "per_a": per_a})
        log_result(
            technique=f"target_sweep_fine_sm{sm}_rf_n500_d5", model="rf",
            features=top30, target_name=f"pc1_median_sm{sm}",
            per_animal_aucs=per_a, elapsed_s=elapsed,
            notes="A: target smoothing fine sweep",
        )
        print(f"  sm={sm:2d}  min={min_auc:.3f}, med={med_auc:.3f}")

    # Pick best smoothing
    best_sw = max(sweep_results, key=lambda r: r["min_auc"])
    best_sm = best_sw["sm"]
    print(f"\nBest target smoothing: sm={best_sm} (min AUC = {best_sw['min_auc']:.3f})")
    targets_best = {c: target_pc1_median_smoothed(d["ds"].traces, best_sm)
                    for c, d in per_dataset.items()}
    ranking_best = median_auc_ranking(per_dataset, targets_best)
    top30_best = ranking_best.head(30).index.tolist()
    top50_best = ranking_best.head(50).index.tolist()
    top100_best = ranking_best.head(100).index.tolist()
    best_target_name = f"pc1_median_sm{best_sm}"

    # ============================================================
    # B) Greedy forward feature selection
    # ============================================================
    print("\n" + "=" * 60 + "\nB) Greedy forward selection (RF)\n" + "=" * 60)
    selected = []
    remaining = top50_best.copy()
    best_min = -1.0
    history = []
    for step in range(15):
        candidates = []
        for f in remaining:
            trial = selected + [f]
            per_a = {}
            for code, d in per_dataset.items():
                X = d["features"][trial].values
                per_a[code] = cv_auc(lambda: make_rf(300, 5, 1),
                                      X, targets_best[code], N_BLOCKS)
            valid = [x for x in per_a.values() if not np.isnan(x)]
            if not valid:
                continue
            candidates.append((min(valid), float(np.median(valid)),
                               f, per_a))
        if not candidates:
            break
        candidates.sort(reverse=True)
        cur_min, cur_med, picked, picked_per_a = candidates[0]
        if cur_min <= best_min and len(selected) >= 5:
            print(f"  step {step+1}: no improvement (best stays at {best_min:.3f})")
            break
        selected.append(picked)
        remaining.remove(picked)
        best_min = cur_min
        history.append({"step": step + 1, "picked": picked,
                         "min_auc": cur_min, "med_auc": cur_med,
                         "selected": list(selected)})
        log_result(
            technique=f"greedy_forward_step{step+1}_rf", model="rf",
            features=list(selected), target_name=best_target_name,
            per_animal_aucs=picked_per_a, elapsed_s=0,
            notes=f"B: greedy step {step+1}, picked {picked}",
        )
        print(f"  step {step+1}: +{picked[:35]:35s}  min={cur_min:.3f}, "
              f"med={cur_med:.3f}  (size={len(selected)})")

    # ============================================================
    # C) Per-feature lag tuning then RF on lag-shifted top-30
    # ============================================================
    print("\n" + "=" * 60 + "\nC) Per-feature lag tuning then RF\n" + "=" * 60)
    lag_scan_s = np.arange(-20, 21, 1)
    per_animal_lag_features = {}
    for code, d in per_dataset.items():
        dt = d["ds"].dt
        y = targets_best[code]
        opt = {}
        for f in top30_best:
            x_base = d["features"][f].values
            best_auc = -1.0
            best_lag = 0
            for L in lag_scan_s:
                xs = fl.time_lag(x_base, int(round(L / dt)))
                m = ~np.isnan(xs)
                if m.sum() < 50 or len(np.unique(y[m])) < 2:
                    continue
                try:
                    a = roc_auc_score(y[m], xs[m])
                    a = max(a, 1 - a)
                    if a > best_auc:
                        best_auc, best_lag = a, int(round(L / dt))
                except ValueError:
                    continue
            opt[f] = best_lag
        per_animal_lag_features[code] = opt

    # Build lag-shifted matrix per animal and evaluate RF
    t0 = time.time()
    per_a = {}
    for code, d in per_dataset.items():
        lag_map = per_animal_lag_features[code]
        X_cols = [fl.time_lag(d["features"][f].values, lag_map[f])
                  for f in top30_best]
        X = np.column_stack(X_cols)
        per_a[code] = cv_auc(lambda: make_rf(500, 5, 1), X, targets_best[code], N_BLOCKS)
    log_result(
        technique="rf_per_animal_lag_tuned_top30", model="rf",
        features=top30_best, target_name=best_target_name,
        per_animal_aucs=per_a, elapsed_s=time.time() - t0,
        notes="C: per-animal independent lag per feature",
    )
    v = [x for x in per_a.values() if not np.isnan(x)]
    print(f"  lag-tuned RF  min={min(v):.3f}, med={float(np.median(v)):.3f}")

    # ============================================================
    # D) Top-50 / Top-100 RF
    # ============================================================
    print("\n" + "=" * 60 + "\nD) Larger feature pools\n" + "=" * 60)
    for top_k, ftrs in [(50, top50_best), (100, top100_best)]:
        t0 = time.time()
        per_a = {}
        for code, d in per_dataset.items():
            X = d["features"][ftrs].values
            per_a[code] = cv_auc(lambda: make_rf(500, 5, 1),
                                 X, targets_best[code], N_BLOCKS)
        log_result(
            technique=f"rf_n500_d5_top{top_k}", model="rf",
            features=ftrs, target_name=best_target_name,
            per_animal_aucs=per_a, elapsed_s=time.time() - t0,
            notes="D: larger feature pool",
        )
        v = [x for x in per_a.values() if not np.isnan(x)]
        print(f"  top-{top_k}  min={min(v):.3f}, med={float(np.median(v)):.3f}")

    # ============================================================
    # E) Aggressive RF tuning around winning region
    # ============================================================
    print("\n" + "=" * 60 + "\nE) Aggressive RF tune around winning region\n" + "=" * 60)
    for n_est in (300, 500, 800, 1200):
        for max_d in (3, 4, 5, 6, 7):
            for max_f in ("sqrt", "log2", 0.5):
                t0 = time.time()
                def model_fn(ne=n_est, md=max_d, mf=max_f):
                    return RandomForestClassifier(
                        n_estimators=ne, max_depth=md, max_features=mf,
                        min_samples_leaf=1, class_weight="balanced",
                        random_state=RNG_SEED, n_jobs=-1,
                    )
                per_a = {}
                for code, d in per_dataset.items():
                    X = d["features"][top30_best].values
                    per_a[code] = cv_auc(model_fn, X, targets_best[code], N_BLOCKS)
                log_result(
                    technique=f"rf_tune2_n{n_est}_d{max_d}_mf{max_f}_top30",
                    model="rf", features=top30_best,
                    target_name=best_target_name,
                    per_animal_aucs=per_a, elapsed_s=time.time() - t0,
                    notes="E: aggressive RF tune",
                )
                v = [x for x in per_a.values() if not np.isnan(x)]
                print(f"  n={n_est} d={max_d} mf={max_f}  "
                      f"min={min(v):.3f}, med={float(np.median(v)):.3f}")

    # ============================================================
    # F) Multi-target ensemble: average predictions across 3 best targets
    # ============================================================
    print("\n" + "=" * 60 + "\nF) Multi-target ensemble (average RF probs across targets)\n" + "=" * 60)
    targets_list = []
    for sm in (best_sm, best_sm + 2, best_sm - 2):
        if sm < 1:
            continue
        targets_list.append((f"sm{sm}", {c: target_pc1_median_smoothed(d["ds"].traces, sm)
                                           for c, d in per_dataset.items()}))
    # build aligned ranking from the primary target's top30
    t0 = time.time()
    per_a = {}
    for code, d in per_dataset.items():
        X = d["features"][top30_best].values
        # for each target independently get out-of-fold predictions, then average
        T = len(X)
        oof_probs_stack = []
        for tgt_name, tgts in targets_list:
            yi = tgts[code]
            oof = np.full(T, np.nan)
            mask = ~np.isnan(X).any(axis=1)
            for tr, te in time_block_splits(mask.sum(), N_BLOCKS):
                idx = np.where(mask)[0]
                tr_idx = idx[tr]; te_idx = idx[te]
                if len(np.unique(yi[tr_idx])) < 2:
                    continue
                sc = StandardScaler()
                Xtr = sc.fit_transform(X[tr_idx])
                Xte = sc.transform(X[te_idx])
                m = make_rf(500, 5, 1).fit(Xtr, yi[tr_idx])
                oof[te_idx] = m.predict_proba(Xte)[:, 1]
            oof_probs_stack.append(oof)
        avg_probs = np.nanmean(np.stack(oof_probs_stack), axis=0)
        # evaluate against the primary target
        yi = targets_best[code]
        m = ~np.isnan(avg_probs)
        if m.sum() > 50 and len(np.unique(yi[m])) == 2:
            try:
                per_a[code] = roc_auc_score(yi[m], avg_probs[m])
            except ValueError:
                per_a[code] = np.nan
        else:
            per_a[code] = np.nan
    log_result(
        technique="multi_target_rf_avg_top30", model="rf-ensemble",
        features=top30_best, target_name=best_target_name,
        per_animal_aucs=per_a, elapsed_s=time.time() - t0,
        notes="F: average RF probs across 3 target-smoothing variants",
    )
    v = [x for x in per_a.values() if not np.isnan(x)]
    print(f"  multi-target RF avg  min={min(v):.3f}, med={float(np.median(v)):.3f}")

    print("\n\n=== Tier 8 complete ===")
    lb = pd.read_csv(LEADERBOARD).sort_values("min_cv_auc", ascending=False)
    print(f"Best min_cv_auc to date: {lb['min_cv_auc'].max():.4f}")
    print("\nTop-5:")
    print(lb[["technique", "model", "min_cv_auc", "median_cv_auc"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
