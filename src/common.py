import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

NOT_FEATURES = {"row_id", "user_id", "problem_id", "date", "split", "solved_first_try"}
TARGET = "solved_first_try"


def add_difficulty(fit_df, apply_df, k=20):
    """Problem first-try solve rate, learned from fit_df ONLY (replaces empty 'rating')."""
    mean = fit_df[TARGET].mean()
    g = fit_df.groupby("problem_id")[TARGET].agg(["sum", "count"])
    rate = (g["sum"] + k * mean) / (g["count"] + k)
    return apply_df.assign(problem_ease=apply_df.problem_id.map(rate).fillna(mean))


def features(df):
    return df[[c for c in df.columns if c not in NOT_FEATURES]].fillna(-1)


def scores(y, p, threshold):
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
                tn=tn, fp=fp, fn=fn, tp=tp)


def best_threshold(y, p):
    grid = np.arange(0.2, 0.81, 0.02)
    return float(max(grid, key=lambda t: f1_score(y, p >= t, zero_division=0)))
