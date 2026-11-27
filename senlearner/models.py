"""Step 2: classifiers, cross-validation and model comparison.

The production model is an L1-regularised logistic regression
(``LR_L1_moderate``). Scaling lives inside a scikit-learn ``Pipeline`` so
cross-validation is leakage-free (the scaler is re-fit on each training fold).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _pipe(estimator) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("clf", estimator)])


def _sk_version() -> tuple[int, int]:
    import sklearn
    major, minor = sklearn.__version__.split(".")[:2]
    return int(major), int(minor)


def _logreg(kind: str, C: float, solver: str, max_iter: int, random_state: int,
            l1_ratio: float | None = None) -> LogisticRegression:
    """LogisticRegression that works before and after scikit-learn 1.8,
    where ``penalty`` was deprecated in favour of ``l1_ratio``."""
    common = dict(C=C, solver=solver, class_weight="balanced",
                  max_iter=max_iter, random_state=random_state)
    ratio = {"l1": 1.0, "l2": 0.0, "elasticnet": l1_ratio}[kind]
    if _sk_version() >= (1, 8):
        return LogisticRegression(l1_ratio=ratio, **common)
    if kind == "elasticnet":
        return LogisticRegression(penalty="elasticnet", l1_ratio=ratio, **common)
    return LogisticRegression(penalty=kind, **common)


def lr_l1_moderate(random_state: int = 0) -> Pipeline:
    """The SenLearner production model."""
    return _pipe(_logreg("l1", C=0.5, solver="saga", max_iter=2500,
                         random_state=random_state))


def candidate_models(random_state: int = 0) -> dict[str, Callable[[], Pipeline]]:
    """Model zoo for an optional bake-off (factories, so each fit is fresh)."""
    rs = random_state
    zoo: dict[str, Callable[[], Pipeline]] = {
        "LR_L1_moderate": lambda: lr_l1_moderate(rs),
        "LR_L1_strong": lambda: _pipe(_logreg("l1", 0.05, "saga", 2500, rs)),
        "LR_L2": lambda: _pipe(_logreg("l2", 1.0, "lbfgs", 2500, rs)),
        "LR_ElasticNet": lambda: _pipe(_logreg("elasticnet", 0.5, "saga", 2500, rs,
                                               l1_ratio=0.5)),
        "RandomForest": lambda: _pipe(RandomForestClassifier(
            n_estimators=300, max_depth=12, class_weight="balanced",
            n_jobs=-1, random_state=rs)),
        "GradientBoosting": lambda: _pipe(GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            random_state=rs)),
    }
    try:
        import xgboost as xgb

        zoo["XGBoost"] = lambda: _pipe(xgb.XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1,
            random_state=rs))
    except ImportError:  # xgboost is optional
        pass
    return zoo


def cross_validate(
    model_factory: Callable[[], Pipeline],
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 0,
) -> pd.DataFrame:
    """Stratified k-fold CV; returns one row of metrics per fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=random_state)
    rows = []
    for fold, (tr, te) in enumerate(skf.split(X, y), start=1):
        model = model_factory()
        model.fit(X[tr], y[tr])
        prob = model.predict_proba(X[te])[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append({
            "fold": fold,
            "accuracy": accuracy_score(y[te], pred),
            "precision": precision_score(y[te], pred, zero_division=0),
            "recall": recall_score(y[te], pred, zero_division=0),
            "f1": f1_score(y[te], pred, zero_division=0),
            "roc_auc": roc_auc_score(y[te], prob),
        })
    return pd.DataFrame(rows)


def compare_models(
    X: np.ndarray, y: np.ndarray, n_splits: int = 5, random_state: int = 0,
) -> pd.DataFrame:
    """Cross-validate every candidate model; summary sorted by mean ROC-AUC."""
    out = []
    for name, factory in candidate_models(random_state).items():
        cv = cross_validate(factory, X, y, n_splits, random_state)
        summ = cv.drop(columns="fold").agg(["mean", "std"]).T
        row = {"model": name}
        for metric, (m, s) in summ.iterrows():
            row[f"{metric}_mean"], row[f"{metric}_std"] = m, s
        out.append(row)
    return (pd.DataFrame(out)
            .sort_values("roc_auc_mean", ascending=False)
            .reset_index(drop=True))


def refit(model_factory: Callable[[], Pipeline], X, y) -> Pipeline:
    """Fit the selected model on all labelled cells."""
    return clone(model_factory()).fit(X, y)
