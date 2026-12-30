"""MEMBER 3: Random Forest and Gradient Boosting."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score
from sklearn.model_selection import GroupKFold, ParameterGrid
from common import TARGET, add_difficulty, best_threshold, features, scores
from config import OUT, SEED

data = pd.read_csv(OUT / "dataset.csv")
train = data[data.split == "train"].reset_index(drop=True)
test = data[data.split == "test"].reset_index(drop=True)

# learners never appear on both sides of a fold
folds = []
for tr, va in GroupKFold(5).split(train, groups=train.user_id):
    a = add_difficulty(train.iloc[tr], train.iloc[tr])
    b = add_difficulty(train.iloc[tr], train.iloc[va])
    folds.append((features(a), a[TARGET], features(b), b[TARGET], va))

MODELS = {
    "dummy": (DummyClassifier, {"strategy": ["prior"]}),
    "random_forest": (RandomForestClassifier,
                      {"n_estimators": [200], "max_depth": [8, 14], "min_samples_leaf": [5, 20],
                       "class_weight": ["balanced"], "random_state": [SEED], "n_jobs": [-1]}),
    "grad_boost": (HistGradientBoostingClassifier,
                   {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [15, 31],
                    "max_iter": [200], "random_state": [SEED]}),
}

Xtr = features(add_difficulty(train, train))
test = add_difficulty(train, test)
Xte, yte = features(test), test[TARGET]
table, fitted = [], {}

for name, (cls, grid) in MODELS.items():
    best = None
    for params in ParameterGrid(grid):
        oof, aucs = np.zeros(len(train)), []
        for X1, y1, X2, y2, va in folds:
            oof[va] = cls(**params).fit(X1, y1).predict_proba(X2)[:, 1]
            aucs.append(roc_auc_score(y2, oof[va]))
        if best is None or np.mean(aucs) > best[0]:
            best = (np.mean(aucs), np.std(aucs), params, oof)
    auc, std, params, oof = best
    thr = best_threshold(train[TARGET], oof)          # chosen on train only
    model = cls(**params).fit(Xtr, train[TARGET])
    p = model.predict_proba(Xte)[:, 1]
    fitted[name] = (model, thr, p)
    table.append(dict(model=name, cv_auc=auc, cv_std=std, threshold=thr, **scores(yte, p, thr)))
    pd.DataFrame(dict(row_id=test.row_id, y_true=yte, p=p, threshold=thr)).to_csv(
        OUT / f"preds_{name}.csv", index=False)
    print(name, params)

table = pd.DataFrame(table)
table.to_csv(OUT / "tree_results.csv", index=False)
print(table.round(3).to_string(index=False))

# pick the winner by CV (never by test score)
name = table[table.model != "dummy"].sort_values("cv_auc").model.iloc[-1]
model, thr, p = fitted[name]
joblib.dump(dict(model=model, threshold=thr, columns=list(Xtr.columns)), OUT / "tree_model.joblib")

ConfusionMatrixDisplay.from_predictions(yte, p >= thr)
plt.title(name); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

imp = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=SEED)
pd.Series(imp.importances_mean, index=Xte.columns).sort_values().tail(12).plot.barh()
plt.tight_layout(); plt.savefig(OUT / "feature_importance.png", dpi=150); plt.close()

# Ethics check: scores by problem difficulty and learner experience
groups = {"difficulty": pd.qcut(test.problem_ease.rank(method="first"), 3, labels=["hard", "medium", "easy"]),
          "experience": pd.cut(test.problems_tried, [-1, 10, 50, np.inf], labels=["0-10", "11-50", "50+"])}
fair = []
for gname, g in groups.items():
    for level in g.cat.categories:
        m = (g == level).to_numpy()
        if m.any():
            fair.append(dict(group=gname, level=level, n=int(m.sum()), **scores(yte[m], p[m], thr)))
pd.DataFrame(fair).to_csv(OUT / "group_scores.csv", index=False)
print(pd.DataFrame(fair).round(3).to_string(index=False))
