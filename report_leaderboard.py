"""Quick view of the current leaderboard, top-N by min_cv_auc."""

from pathlib import Path
import json
import pandas as pd

LB = Path(__file__).resolve().parent / "leaderboard.csv"

if not LB.exists():
    print("(no leaderboard yet)")
    raise SystemExit(0)

df = pd.read_csv(LB)
print(f"Leaderboard: {len(df)} entries")
print()

top = df.sort_values("min_cv_auc", ascending=False).head(20)
view = top[["technique", "model", "min_cv_auc", "median_cv_auc",
            "mean_cv_auc", "features", "neural_target", "elapsed_s"]]
view["features"] = view["features"].apply(lambda s: ", ".join(json.loads(s))[:80])
print(view.to_string(index=False))
print()
print(f"Best min_cv_auc: {df['min_cv_auc'].max():.4f}")
print(f"By technique max:\n{df.groupby('technique')['min_cv_auc'].max().sort_values(ascending=False).head(10)}")
