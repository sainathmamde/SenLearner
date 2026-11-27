"""Model interpretation: coefficients and SHAP values."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def coefficients(model: Pipeline, feature_names) -> pd.DataFrame:
    """Non-zero logistic regression coefficients (genes kept by the L1 penalty)."""
    clf = model.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        raise TypeError("coefficients() needs a linear model.")
    coef = clf.coef_.ravel()
    df = pd.DataFrame({"gene": list(feature_names), "coef": coef})
    df = df[df.coef != 0].assign(abs_coef=lambda d: d.coef.abs())
    return df.sort_values("abs_coef", ascending=False).reset_index(drop=True)


def shap_values(
    model: Pipeline,
    X: np.ndarray,
    feature_names,
    background: np.ndarray | None = None,
    max_background: int = 1000,
    random_state: int = 0,
) -> pd.DataFrame:
    """Per-cell SHAP values (cells x genes) on the model's scaled input.

    Uses ``shap.LinearExplainer`` for linear models and ``shap.TreeExplainer``
    for tree ensembles.
    """
    import shap

    scaler, clf = model.named_steps["scaler"], model.named_steps["clf"]
    Xs = scaler.transform(X)
    if background is None:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(Xs), size=min(max_background, len(Xs)), replace=False)
        background = Xs[idx]
    else:
        background = scaler.transform(background)

    if hasattr(clf, "coef_"):
        explainer = shap.LinearExplainer(clf, background)
        vals = explainer.shap_values(Xs)
    else:
        explainer = shap.TreeExplainer(clf)
        vals = explainer.shap_values(Xs)
        if isinstance(vals, list):
            vals = vals[1]
        elif getattr(vals, "ndim", 2) == 3:
            vals = vals[:, :, 1]
    return pd.DataFrame(np.asarray(vals), columns=list(feature_names))


def mean_abs_shap(shap_df: pd.DataFrame) -> pd.Series:
    """Global gene importance: mean |SHAP| across cells."""
    return shap_df.abs().mean().sort_values(ascending=False)
