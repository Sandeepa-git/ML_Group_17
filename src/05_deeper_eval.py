"""MEMBER 3: confidence intervals, calibration, and RF vs GB difference."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import brier_score_loss, roc_auc_score
from config import OUT, SEED

users = pd.read_csv(OUT / "dataset.csv", usecols=["row_id", "user_id"])
preds = {f.stem[6:]: pd.read_csv(f).merge(users, on="row_id").set_index("row_id")
         for f in sorted(OUT.glob("preds_*.csv"))}
ids = sorted(set.intersection(*(set(d.index) for d in preds.values())))
preds = {n: d.loc[ids] for n, d in preds.items()}
first = next(iter(preds.values()))
y = first.y_true.to_numpy()
groups = list(first.groupby("user_id").indices.values())

# resample LEARNERS (not rows): rows from one learner are related
rng = np.random.default_rng(SEED)
boot = {n: [] for n in preds}
for _ in range(1000):
    idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
    for n, d in preds.items():
        boot[n].append(roc_auc_score(y[idx], d.p.to_numpy()[idx]))

rows = []
for n, d in preds.items():
    lo, hi = np.percentile(boot[n], [2.5, 97.5])
    rows.append(dict(model=n, auc=roc_auc_score(y, d.p), ci_low=lo, ci_high=hi,
                     brier=brier_score_loss(y, d.p)))       # lower = better probabilities
res = pd.DataFrame(rows)
res.to_csv(OUT / "confidence_intervals.csv", index=False)
print(res.round(4).to_string(index=False))

if {"random_forest", "grad_boost"} <= set(boot):
    diff = np.array(boot["random_forest"]) - np.array(boot["grad_boost"])
    lo, hi = np.percentile(diff, [2.5, 97.5])
    print(f"\nRF - GB AUC: {diff.mean():.4f}  (95% CI {lo:.4f} to {hi:.4f})")
    print("Interval includes 0: no clear winner" if lo <= 0 <= hi else "Clear difference")

ax = plt.gca()
for n, d in preds.items():
    if n != "dummy":
        CalibrationDisplay.from_predictions(y, d.p, n_bins=10, name=n, ax=ax)
plt.savefig(OUT / "calibration.png", dpi=150)