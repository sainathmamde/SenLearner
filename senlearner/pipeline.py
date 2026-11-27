"""End-to-end SenLearner workflow, run separately for each cell type."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from anndata import AnnData

from . import explain, features, labeling, models


@dataclass
class CellTypeResult:
    cell_type: str
    genes: list[str]
    model: object
    threshold: float
    cv: pd.DataFrame
    n_senescent_train: int
    n_non_senescent_train: int
    comparison: pd.DataFrame | None = None
    coefficients: pd.DataFrame | None = None


@dataclass
class SenLearner:
    """Identify senescent cells in single-cell RNA data.

    Parameters
    ----------
    signature_genes
        Senescence gene set used to derive training labels.
    cell_type_key, sample_key
        Columns in ``adata.obs`` with cell type and sample identity.
    top_frac, bottom_frac
        Fractions of scores used for senescent / non-senescent labels.
    cdki_genes, cdki_min_expr
        CDK inhibitors required (any, above threshold) for a senescent label.
    exclude_signature_genes
        Removed from the signature before scoring (proliferation genes).
    exclude_feature_genes
        Removed from model features (e.g. cell cycle genes).
    min_expr, min_frac_cells
        Feature selection: expressed above ``min_expr`` in >= ``min_frac_cells``.
    min_class_size
        Cell types with fewer labelled cells in either class are skipped.
    """

    signature_genes: Sequence[str]
    cell_type_key: str = "cell_type"
    sample_key: str = "sample"
    top_frac: float = 0.10
    bottom_frac: float = 0.30
    cdki_genes: Sequence[str] = labeling.DEFAULT_CDKI_GENES
    cdki_min_expr: float = 0.5
    exclude_signature_genes: Sequence[str] = labeling.DEFAULT_PROLIFERATION_GENES
    exclude_feature_genes: Sequence[str] = ()
    min_expr: float = 0.1
    min_frac_cells: float = 0.01
    n_splits: int = 5
    min_class_size: int = 20
    random_state: int = 0
    results_: dict[str, CellTypeResult] = field(default_factory=dict, init=False)

    # ------------------------------------------------------------------ labels
    def label(self, adata: AnnData) -> AnnData:
        labeling.score_signature(
            adata, self.signature_genes, self.cell_type_key,
            exclude_genes=self.exclude_signature_genes,
            random_state=self.random_state)
        labeling.label_cells(
            adata, self.cell_type_key, self.sample_key,
            top_frac=self.top_frac, bottom_frac=self.bottom_frac,
            cdki_genes=self.cdki_genes, cdki_min_expr=self.cdki_min_expr)
        return adata

    # ------------------------------------------------------------- fit/predict
    def fit_predict(
        self,
        adata: AnnData,
        compare: bool = False,
        cell_types: Sequence[str] | None = None,
    ) -> AnnData:
        """Label, train and score every cell. Results are written to ``adata.obs``:

        * ``senescence_score``    signature score used for labelling
        * ``senlearner_label``    training label
        * ``senlearner_prob``     predicted senescence probability (0-1)
        * ``senlearner_senescent`` probability above the cell-type threshold
        """
        if "senlearner_label" not in adata.obs:
            self.label(adata)

        prob = pd.Series(np.nan, index=adata.obs_names)
        call = pd.Series(False, index=adata.obs_names)
        cts = cell_types or list(adata.obs[self.cell_type_key].unique())

        for ct in cts:
            sub = adata[adata.obs[self.cell_type_key] == ct]
            lab = sub.obs["senlearner_label"].astype(str).to_numpy()
            is_lab = np.isin(lab, [labeling.SENESCENT, labeling.NON_SENESCENT])
            y = (lab[is_lab] == labeling.SENESCENT).astype(int)
            n_pos, n_neg = int(y.sum()), int((1 - y).sum())
            if min(n_pos, n_neg) < self.min_class_size:
                print(f"[SenLearner] skip {ct}: {n_pos} senescent / "
                      f"{n_neg} non-senescent labelled cells")
                continue

            genes = features.select_features(
                sub, self.min_expr, self.min_frac_cells,
                exclude_genes=self.exclude_feature_genes)
            X_all = _dense(sub[:, genes].X)
            X_lab = X_all[is_lab]

            comparison = None
            if compare:
                comparison = models.compare_models(
                    X_lab, y, self.n_splits, self.random_state)

            factory = lambda: models.lr_l1_moderate(self.random_state)  # noqa: E731
            cv = models.cross_validate(factory, X_lab, y, self.n_splits,
                                       self.random_state)
            model = models.refit(factory, X_lab, y)

            p = model.predict_proba(X_all)[:, 1]
            p_lab = p[is_lab]
            threshold = float(p_lab[y == 1].min())  # lowest-scoring senescent training cell

            prob.loc[sub.obs_names] = p
            call.loc[sub.obs_names] = p >= threshold

            self.results_[ct] = CellTypeResult(
                cell_type=ct, genes=genes, model=model, threshold=threshold,
                cv=cv, n_senescent_train=n_pos, n_non_senescent_train=n_neg,
                comparison=comparison,
                coefficients=explain.coefficients(model, genes))
            print(f"[SenLearner] {ct}: ROC-AUC {cv.roc_auc.mean():.3f} "
                  f"± {cv.roc_auc.std():.3f}, threshold {threshold:.3f}, "
                  f"{int((p >= threshold).sum())} senescent / {len(p)} cells")

        adata.obs["senlearner_prob"] = prob.values
        adata.obs["senlearner_senescent"] = call.values
        return adata

    # ----------------------------------------------------------------- outputs
    def summary(self) -> pd.DataFrame:
        rows = []
        for ct, r in self.results_.items():
            rows.append({
                "cell_type": ct,
                "n_genes": len(r.genes),
                "n_genes_selected_by_L1": len(r.coefficients),
                "n_senescent_train": r.n_senescent_train,
                "n_non_senescent_train": r.n_non_senescent_train,
                "roc_auc_mean": r.cv.roc_auc.mean(),
                "f1_mean": r.cv.f1.mean(),
                "threshold": r.threshold,
            })
        return pd.DataFrame(rows)

    def shap(self, adata: AnnData, cell_type: str, **kwargs) -> pd.DataFrame:
        """SHAP values for all cells of one cell type."""
        r = self.results_[cell_type]
        sub = adata[adata.obs[self.cell_type_key] == cell_type]
        df = explain.shap_values(r.model, _dense(sub[:, r.genes].X), r.genes,
                                 random_state=self.random_state, **kwargs)
        df.index = sub.obs_names
        return df


def _dense(x) -> np.ndarray:
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)
