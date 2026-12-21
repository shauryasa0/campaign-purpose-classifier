"""Hyperparameter trials: run a grid from a JSON file and log every trial to a CSV.

Only the training split is used (5-fold CV), so the held-out test set stays untouched
until you pick a final configuration.
"""

from __future__ import annotations

import itertools
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .model import build_pipeline

TUNABLE = {"n_estimators", "learning_rate", "max_depth", "n_clusters"}


def expand_grid(grid: dict) -> list[dict]:
    unknown = set(grid) - TUNABLE
    if unknown:
        raise ValueError(f"Unknown parameters {sorted(unknown)}; tunable: {sorted(TUNABLE)}")
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def run_trials(df: pd.DataFrame, grid: dict, log_path: Path, note: str = "", cv_folds: int = 5,
               random_state: int = 0) -> pd.DataFrame:
    X, y = df.drop(columns=["purpose"]), df["purpose"]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=random_state)
    cv = StratifiedKFold(cv_folds, shuffle=True, random_state=random_state)

    rows = []
    for params in expand_grid(grid):
        t0 = time.time()
        scores = cross_val_score(build_pipeline(**params, random_state=random_state), X_tr, y_tr, cv=cv,
                                 scoring="f1_macro", n_jobs=-1)
        row = {"timestamp": datetime.now().isoformat(timespec="seconds"), **params,
               "cv_macro_f1_mean": round(scores.mean(), 4), "cv_macro_f1_std": round(scores.std(), 4),
               "seconds": round(time.time() - t0, 1), "note": note}
        rows.append(row)
        print(json.dumps(row))

    out = pd.DataFrame(rows)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
    return out.sort_values("cv_macro_f1_mean", ascending=False)
