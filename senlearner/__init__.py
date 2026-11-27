"""SenLearner: interpretable machine learning for senescent cell identification."""

from .labeling import (DEFAULT_CDKI_GENES, DEFAULT_PROLIFERATION_GENES,
                       label_cells, load_gene_set, score_signature)
from .features import select_features
from .models import compare_models, cross_validate, lr_l1_moderate
from .explain import coefficients, mean_abs_shap, shap_values
from .pipeline import SenLearner

__version__ = "0.1.0"

__all__ = [
    "SenLearner", "score_signature", "label_cells", "load_gene_set",
    "select_features", "lr_l1_moderate", "cross_validate", "compare_models",
    "coefficients", "shap_values", "mean_abs_shap",
    "DEFAULT_CDKI_GENES", "DEFAULT_PROLIFERATION_GENES",
]
