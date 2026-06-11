"""
Long-running combination-technique search to push min CV AUC across the
4 chosen datasets:
    2025-09-25-07, 2025-09-18-01, 2025-09-11-04, 2025-10-15-02

Target by default: PC1-median binarization of z-scored neural traces.
Metric optimized: MIN CV AUC across the 4 animals (most stringent).
Time-blocked 5-fold CV within each animal.

Each technique appends its best (or top-K) results to leaderboard.csv with
columns: technique, model, features, neural_target, per_animal_aucs JSON,
min_cv_auc, median_cv_auc, mean_cv_auc, elapsed_s, timestamp, notes.

Run:  uv run python combo_search.py [--tier 1,2,3,4]
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import alignment_utils as au
import feature_library as fl

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
DATA_ROOT = Path(
    "/store1/lauren/Whole_Brain_Imaging/2025_cAMPWBITest/data_processed"
)
OUT_ROOT = Path(__file__).resolve().parent
LEADERBOARD = OUT_ROOT / "leaderboard.csv"
CODES = ["2025-09-25-07", "2025-09-18-01", "2025-09-11-04", "2025-10-15-02"]
RNG_SEED = 0
N_BLOCKS = 5

# --------------------------------------------------------------------------
# Data loading and target generators
# --------------------------------------------------------------------------

def find_h5(code: str) -> Path | None:
    for suffix in ("_output", "_output_original"):
        h5 = DATA_ROOT / f"{code}{suffix}" / f"{code}-data.h5"
        if h5.exists():
            return h5
    return None


def load_all_datasets():
    out = {}
    for code in CODES:
        h5 = find_h5(code)
        if h5 is None:
            print(f"[skip {code}] missing H5")
            continue
        ds = au.load_dataset(h5)
        features, _ = fl.build_feature_library(ds, h5, random_state=RNG_SEED)
        out[code] = {"ds": ds, "features": features, "h5": h5}
    return out


def target_pc1_median(traces, smooth_frames=0):
    pc1 = PCA(n_components=1, random_state=RNG_SEED).fit_transform(traces)[:, 0]
    if smooth_frames > 1:
        pc1 = pd.Series(pc1).rolling(smooth_frames, center=True, min_periods=1).mean().values
    return (pc1 > np.median(pc1)).astype(int), {"name": f"pc1_median_sm{smooth_frames}"}


def target_pc2_median(traces):
    pc = PCA(n_components=2, random_state=RNG_SEED).fit_transform(traces)[:, 1]
    return (pc > np.median(pc)).astype(int), {"name": "pc2_median"}


def target_pc1_kmeans(traces):
    """K-means split on 1D PC1 (basically same as median for k=2)."""
    from sklearn.cluster import KMeans
    pc1 = PCA(n_components=1, random_state=RNG_SEED).fit_transform(traces)
    km = KMeans(n_clusters=2, random_state=RNG_SEED, n_init=10).fit(pc1)
    return km.labels_, {"name": "pc1_kmeans"}


def target_multi_pc_hmm(traces, n_pcs=5):
    from hmmlearn.hmm import GaussianHMM
    Z = PCA(n_components=n_pcs, random_state=RNG_SEED).fit_transform(traces)
    h = GaussianHMM(n_components=2, covariance_type="full",
                    n_iter=200, tol=1e-4, random_state=RNG_SEED).fit(Z)
    return h.predict(Z).astype(int), {"name": f"multipc_hmm_n{n_pcs}"}


def target_neural_hmm_orig(traces, n_pcs=10):
    s, _ = au.fit_neural_hmm(traces, n_states=2, n_pcs=n_pcs, random_state=RNG_SEED)
    return s.astype(int), {"name": f"neural_hmm_pcs{n_pcs}"}


# --------------------------------------------------------------------------
# CV utilities
# --------------------------------------------------------------------------

def time_block_splits(T, n_blocks):
    block = T // n_blocks
    for b in range(n_blocks):
        s = b * block
        e = (b + 1) * block if b < n_blocks - 1 else T
        test = np.arange(s, e)
        train = np.concatenate([np.arange(0, s), np.arange(e, T)])
        yield train, test


def cv_auc(model_fn, X, y, n_blocks):
    mask = ~np.isnan(X).any(axis=1)
    if mask.sum() < 100 or len(np.unique(y[mask])) < 2:
        return np.nan
    Xc, yc = X[mask], y[mask]
    aucs = []
    for tr, te in time_block_splits(len(yc), n_blocks):
        if len(np.unique(yc[tr])) < 2 or len(np.unique(yc[te])) < 2:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xc[tr])
        Xte = sc.transform(Xc[te])
        m = model_fn()
        m.fit(Xtr, yc[tr])
        try:
            p = m.predict_proba(Xte)[:, 1]
        except (AttributeError, IndexError):
            p = m.decision_function(Xte) if hasattr(m, "decision_function") else m.predict(Xte)
        try:
            aucs.append(roc_auc_score(yc[te], p))
        except ValueError:
            continue
    return float(np.mean(aucs)) if aucs else np.nan


# Model factories ---------------------------------------------------------

def make_l2():
    return LogisticRegression(C=1.0, class_weight="balanced",
                              solver="lbfgs", max_iter=500,
                              random_state=RNG_SEED)


def make_rf():
    return RandomForestClassifier(n_estimators=200, max_depth=None,
                                  class_weight="balanced",
                                  random_state=RNG_SEED, n_jobs=-1)


def make_gbm():
    return GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        random_state=RNG_SEED,
    )


def make_svm_rbf():
    return SVC(C=1.0, kernel="rbf", gamma="scale",
               class_weight="balanced", probability=True,
               random_state=RNG_SEED)


# --------------------------------------------------------------------------
# Leaderboard
# --------------------------------------------------------------------------

def log_result(technique, model, features, target_name,
               per_animal_aucs, elapsed_s, notes=""):
    aucs = [v for v in per_animal_aucs.values() if v is not None and not np.isnan(v)]
    if not aucs:
        return
    row = {
        "technique": technique,
        "model": model,
        "features": json.dumps(list(features) if hasattr(features, "__iter__") and not isinstance(features, str) else [features]),
        "neural_target": target_name,
        "per_animal_aucs": json.dumps(per_animal_aucs),
        "min_cv_auc": float(np.min(aucs)),
        "median_cv_auc": float(np.median(aucs)),
        "mean_cv_auc": float(np.mean(aucs)),
        "elapsed_s": elapsed_s,
        "timestamp": pd.Timestamp.now().isoformat(),
        "notes": notes,
    }
    df = pd.DataFrame([row])
    header = not LEADERBOARD.exists()
    df.to_csv(LEADERBOARD, mode="a", header=header, index=False)


# --------------------------------------------------------------------------
# Univariate ranking helper (per-animal AUC for each feature)
# --------------------------------------------------------------------------

def per_animal_univariate_auc(per_dataset, target_fn):
    """Returns DataFrame (feature x dataset) of univariate AUC under given target."""
    out = {}
    for code, d in per_dataset.items():
        traces = d["ds"].traces
        y, _ = target_fn(traces) if "target_fn" else (None, None)
    # actually compute below
    cols = {}
    for code, d in per_dataset.items():
        traces = d["ds"].traces
        y, _ = target_fn(traces)
        feats = d["features"]
        aucs = {}
        for col in feats.columns:
            x = feats[col].values
            m = ~np.isnan(x)
            if m.sum() < 50 or len(np.unique(y[m])) < 2:
                aucs[col] = np.nan
                continue
            try:
                a = roc_auc_score(y[m], x[m])
                aucs[col] = float(max(a, 1 - a))
            except ValueError:
                aucs[col] = np.nan
        cols[code] = pd.Series(aucs)
    return pd.DataFrame(cols)


def top_n_by_median(auc_wide, n):
    return auc_wide.median(axis=1).sort_values(ascending=False).head(n).index.tolist()


def get_targets(per_dataset, target_fn):
    """Cache the (target, meta) per dataset for one neural target."""
    out = {}
    meta = {}
    for code, d in per_dataset.items():
        y, m = target_fn(d["ds"].traces)
        out[code] = y
        meta = m
    return out, meta


# --------------------------------------------------------------------------
# Search techniques
# --------------------------------------------------------------------------

def search_pairs(per_dataset, targets, target_name, feature_pool, model_name,
                 model_fn, top_k_log=10, technique_name=None):
    """Try all pairs from feature_pool, log top-K by min CV AUC."""
    name = technique_name or f"pairs_{model_name}_top{len(feature_pool)}"
    print(f"\n[{name}] {len(feature_pool)*(len(feature_pool)-1)//2} pairs × {len(per_dataset)} animals")
    t0 = time.time()
    rows = []
    for f1, f2 in combinations(feature_pool, 2):
        per_a = {}
        for code, d in per_dataset.items():
            X = d["features"][[f1, f2]].values
            per_a[code] = cv_auc(model_fn, X, targets[code], N_BLOCKS)
        valid = [v for v in per_a.values() if v is not None and not np.isnan(v)]
        if not valid:
            continue
        rows.append({"f1": f1, "f2": f2, "per_a": per_a,
                     "min_cv_auc": float(np.min(valid))})
    rows.sort(key=lambda r: -r["min_cv_auc"])
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s, top min_cv_auc = {rows[0]['min_cv_auc']:.3f}"
          if rows else "  no valid pairs")
    for r in rows[:top_k_log]:
        log_result(
            technique=name, model=model_name,
            features=[r["f1"], r["f2"]], target_name=target_name,
            per_animal_aucs=r["per_a"], elapsed_s=elapsed,
        )
    return rows


def search_triples(per_dataset, targets, target_name, feature_pool, model_name,
                   model_fn, top_k_log=10, technique_name=None):
    name = technique_name or f"triples_{model_name}_top{len(feature_pool)}"
    n_combos = len(feature_pool) * (len(feature_pool)-1) * (len(feature_pool)-2) // 6
    print(f"\n[{name}] {n_combos} triples × {len(per_dataset)} animals")
    t0 = time.time()
    rows = []
    for i, (f1, f2, f3) in enumerate(combinations(feature_pool, 3)):
        per_a = {}
        for code, d in per_dataset.items():
            X = d["features"][[f1, f2, f3]].values
            per_a[code] = cv_auc(model_fn, X, targets[code], N_BLOCKS)
        valid = [v for v in per_a.values() if v is not None and not np.isnan(v)]
        if not valid:
            continue
        rows.append({"feats": (f1, f2, f3), "per_a": per_a,
                     "min_cv_auc": float(np.min(valid))})
    rows.sort(key=lambda r: -r["min_cv_auc"])
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s, top min_cv_auc = "
          + (f"{rows[0]['min_cv_auc']:.3f}" if rows else "n/a"))
    for r in rows[:top_k_log]:
        log_result(
            technique=name, model=model_name,
            features=list(r["feats"]), target_name=target_name,
            per_animal_aucs=r["per_a"], elapsed_s=elapsed,
        )
    return rows


def search_quadruples(per_dataset, targets, target_name, feature_pool,
                      model_name, model_fn, top_k_log=10, technique_name=None):
    name = technique_name or f"quadruples_{model_name}_top{len(feature_pool)}"
    n_combos = len(list(combinations(feature_pool, 4)))
    print(f"\n[{name}] {n_combos} quadruples × {len(per_dataset)} animals")
    t0 = time.time()
    rows = []
    for combo in combinations(feature_pool, 4):
        per_a = {}
        for code, d in per_dataset.items():
            X = d["features"][list(combo)].values
            per_a[code] = cv_auc(model_fn, X, targets[code], N_BLOCKS)
        valid = [v for v in per_a.values() if v is not None and not np.isnan(v)]
        if not valid:
            continue
        rows.append({"feats": combo, "per_a": per_a,
                     "min_cv_auc": float(np.min(valid))})
    rows.sort(key=lambda r: -r["min_cv_auc"])
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s, top min_cv_auc = "
          + (f"{rows[0]['min_cv_auc']:.3f}" if rows else "n/a"))
    for r in rows[:top_k_log]:
        log_result(
            technique=name, model=model_name,
            features=list(r["feats"]), target_name=target_name,
            per_animal_aucs=r["per_a"], elapsed_s=elapsed,
        )
    return rows


def model_on_full_pool(per_dataset, targets, target_name, pool, model_name,
                       model_fn, technique_name=None):
    name = technique_name or f"full_pool_{model_name}_top{len(pool)}"
    print(f"\n[{name}] training on all top-{len(pool)} simultaneously")
    t0 = time.time()
    per_a = {}
    for code, d in per_dataset.items():
        X = d["features"][pool].values
        per_a[code] = cv_auc(model_fn, X, targets[code], N_BLOCKS)
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s, per-animal AUCs = "
          f"{ {k: round(v, 3) if v is not None and not np.isnan(v) else None for k, v in per_a.items()} }")
    log_result(
        technique=name, model=model_name,
        features=pool, target_name=target_name,
        per_animal_aucs=per_a, elapsed_s=elapsed,
    )
    return per_a


def interaction_pairs(per_dataset, targets, target_name, feature_pool, model_name,
                      model_fn, top_k_log=10):
    """For each pair (f1, f2), build [f1, f2, f1*f2] and evaluate."""
    name = f"interactions_{model_name}_top{len(feature_pool)}"
    print(f"\n[{name}] {len(feature_pool)*(len(feature_pool)-1)//2} pairs with interaction")
    t0 = time.time()
    rows = []
    for f1, f2 in combinations(feature_pool, 2):
        per_a = {}
        for code, d in per_dataset.items():
            x1 = d["features"][f1].values
            x2 = d["features"][f2].values
            X = np.column_stack([x1, x2, x1 * x2])
            per_a[code] = cv_auc(model_fn, X, targets[code], N_BLOCKS)
        valid = [v for v in per_a.values() if v is not None and not np.isnan(v)]
        if not valid:
            continue
        rows.append({"f1": f1, "f2": f2, "per_a": per_a,
                     "min_cv_auc": float(np.min(valid))})
    rows.sort(key=lambda r: -r["min_cv_auc"])
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s, top min_cv_auc = "
          + (f"{rows[0]['min_cv_auc']:.3f}" if rows else "n/a"))
    for r in rows[:top_k_log]:
        log_result(
            technique=name, model=model_name,
            features=[r["f1"], r["f2"], f"{r['f1']}*{r['f2']}"],
            target_name=target_name,
            per_animal_aucs=r["per_a"], elapsed_s=elapsed,
        )
    return rows


# --------------------------------------------------------------------------
# Main driver: tiered execution
# --------------------------------------------------------------------------

def main(tiers):
    print(f"Loading {len(CODES)} datasets...")
    per_dataset = load_all_datasets()
    print(f"  loaded: {list(per_dataset.keys())}")

    # --- Default target = PC1-median ---
    target_fn_default = target_pc1_median
    targets_default, target_meta = get_targets(per_dataset, target_fn_default)
    target_name_default = target_meta["name"]
    print(f"Target = {target_name_default}")

    # Univariate ranking for feature-pool seeding
    print("\nComputing univariate AUC ranking...")
    auc_wide = per_animal_univariate_auc(per_dataset, target_fn_default)
    auc_wide.to_csv(OUT_ROOT / "round3_univariate_auc_wide.csv")
    top30 = top_n_by_median(auc_wide, 30)
    top50 = top_n_by_median(auc_wide, 50)
    top100 = top_n_by_median(auc_wide, 100)
    top150 = top_n_by_median(auc_wide, 150)
    top20 = top_n_by_median(auc_wide, 20)
    print(f"  top-5 by median AUC: {top30[:5]}")

    # ============================================================
    # Tier 1: cheap wins
    # ============================================================
    if 1 in tiers:
        print("\n" + "=" * 60 + "\nTIER 1: cheap wins\n" + "=" * 60)
        # Larger pair pools
        search_pairs(per_dataset, targets_default, target_name_default,
                     top50, "l2_logistic", make_l2,
                     technique_name="pairs_l2_top50")
        search_pairs(per_dataset, targets_default, target_name_default,
                     top100, "l2_logistic", make_l2,
                     technique_name="pairs_l2_top100")
        # RF on the top pool
        model_on_full_pool(per_dataset, targets_default, target_name_default,
                           top30, "rf", make_rf,
                           technique_name="full_pool_rf_top30")
        model_on_full_pool(per_dataset, targets_default, target_name_default,
                           top50, "rf", make_rf,
                           technique_name="full_pool_rf_top50")
        # GBM on the top pool
        model_on_full_pool(per_dataset, targets_default, target_name_default,
                           top30, "gbm", make_gbm,
                           technique_name="full_pool_gbm_top30")
        # Logistic L2 on the full pool (for baseline)
        model_on_full_pool(per_dataset, targets_default, target_name_default,
                           top30, "l2_logistic", make_l2,
                           technique_name="full_pool_l2_top30")

    # ============================================================
    # Tier 2: pair-search across model families + interactions
    # ============================================================
    if 2 in tiers:
        print("\n" + "=" * 60 + "\nTIER 2: model-family pair search + interactions\n" + "=" * 60)
        search_pairs(per_dataset, targets_default, target_name_default,
                     top30, "rf", make_rf,
                     technique_name="pairs_rf_top30")
        search_pairs(per_dataset, targets_default, target_name_default,
                     top30, "gbm", make_gbm,
                     technique_name="pairs_gbm_top30")
        interaction_pairs(per_dataset, targets_default, target_name_default,
                          top30, "l2_logistic", make_l2)

    # ============================================================
    # Tier 3: triples
    # ============================================================
    if 3 in tiers:
        print("\n" + "=" * 60 + "\nTIER 3: triples\n" + "=" * 60)
        search_triples(per_dataset, targets_default, target_name_default,
                       top30, "l2_logistic", make_l2)
        search_triples(per_dataset, targets_default, target_name_default,
                       top30, "rf", make_rf,
                       technique_name="triples_rf_top30")

    # ============================================================
    # Tier 4: alternative neural targets
    # ============================================================
    if 4 in tiers:
        print("\n" + "=" * 60 + "\nTIER 4: alternative neural targets\n" + "=" * 60)
        for fn, label in [
            (lambda tr: target_pc1_median(tr, smooth_frames=8), "pc1_median_sm8"),
            (target_pc2_median, "pc2_median"),
            (lambda tr: target_multi_pc_hmm(tr, n_pcs=5), "multipc_hmm_n5"),
            (lambda tr: target_multi_pc_hmm(tr, n_pcs=3), "multipc_hmm_n3"),
            (lambda tr: target_neural_hmm_orig(tr, n_pcs=10), "neural_hmm_pcs10"),
        ]:
            print(f"\n  -- target: {label} --")
            try:
                tg, _ = get_targets(per_dataset, fn)
            except Exception as e:
                print(f"    failed: {e}")
                continue
            # Re-rank features under new target
            auc_w = per_animal_univariate_auc(per_dataset, fn)
            top30_t = auc_w.median(axis=1).sort_values(ascending=False).head(30).index.tolist()
            search_pairs(per_dataset, tg, label,
                         top30_t, "l2_logistic", make_l2,
                         technique_name=f"pairs_l2_top30_target_{label}")
            model_on_full_pool(per_dataset, tg, label,
                               top30_t, "rf", make_rf,
                               technique_name=f"full_pool_rf_top30_target_{label}")

    # ============================================================
    # Tier 5: triples with broader pool + quadruples on tighter pool
    # ============================================================
    if 5 in tiers:
        print("\n" + "=" * 60 + "\nTIER 5: bigger searches\n" + "=" * 60)
        search_triples(per_dataset, targets_default, target_name_default,
                       top50, "l2_logistic", make_l2,
                       technique_name="triples_l2_top50")
        search_quadruples(per_dataset, targets_default, target_name_default,
                          top20, "l2_logistic", make_l2,
                          technique_name="quadruples_l2_top20")

    # ============================================================
    # Tier 6: exotic model families
    # ============================================================
    if 6 in tiers:
        print("\n" + "=" * 60 + "\nTIER 6: exotic models\n" + "=" * 60)
        # SVM RBF on the top pool
        model_on_full_pool(per_dataset, targets_default, target_name_default,
                           top30, "svm_rbf", make_svm_rbf,
                           technique_name="full_pool_svmrbf_top30")
        # Search pairs with RBF SVM (slow)
        search_pairs(per_dataset, targets_default, target_name_default,
                     top20, "svm_rbf", make_svm_rbf,
                     technique_name="pairs_svmrbf_top20")

    print("\n\n=== combo_search complete ===")
    if LEADERBOARD.exists():
        lb = pd.read_csv(LEADERBOARD).sort_values("min_cv_auc", ascending=False)
        print(f"Leaderboard size: {len(lb)} rows")
        print("\nTop-10 by min_cv_auc:")
        print(lb[["technique", "model", "min_cv_auc", "median_cv_auc"]]
              .head(10).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=str, default="1,2,3,4,5,6",
                        help="comma-separated tier indices to run")
    args = parser.parse_args()
    tiers = sorted(set(int(t) for t in args.tier.split(",") if t.strip()))
    print(f"Running tiers: {tiers}")
    main(tiers)
