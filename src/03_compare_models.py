"""Compare all members' models. Each outputs/preds_<name>.csv needs: row_id,y_true,p,threshold"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import RocCurveDisplay
from common import scores
from config import OUT

files = sorted(OUT.glob("preds_*.csv"))
preds = {f.stem[6:]: pd.read_csv(f) for f in files}
common_ids = set.intersection(*(set(d.row_id) for d in preds.values()))  # same rows for all
ax, rows = plt.gca(), []
for name, d in preds.items():
    d = d[d.row_id.isin(common_ids)]
    rows.append(dict(model=name, n=len(d), **scores(d.y_true, d.p, d.threshold.iloc[0])))
    RocCurveDisplay.from_predictions(d.y_true, d.p, name=name, ax=ax)
res = pd.DataFrame(rows)
res.to_csv(OUT / "model_comparison.csv", index=False)
print(res.round(3).to_string(index=False))
plt.savefig(OUT / "roc_all.png", dpi=150)
