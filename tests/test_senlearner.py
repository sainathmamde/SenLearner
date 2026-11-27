import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from quickstart import simulate  # noqa: E402

from senlearner import SenLearner, label_cells, score_signature  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return simulate(n_cells=1500, n_genes=300, seed=1)


def test_labels(data):
    adata, sig = data
    adata = adata.copy()
    score_signature(adata, sig, "cell_type")
    label_cells(adata, "cell_type", "sample")
    counts = adata.obs.senlearner_label.value_counts()
    assert counts["senescent"] > 0 and counts["non_senescent"] > 0
    # proliferation genes are dropped from the signature before scoring
    assert "Ccnd1" not in adata.uns["senlearner"]["signature_genes_used"]


def test_fit_predict(data):
    adata, sig = data
    adata = adata.copy()
    sl = SenLearner(signature_genes=sig, min_class_size=10)
    sl.fit_predict(adata)
    p = adata.obs.senlearner_prob.dropna()
    assert ((p >= 0) & (p <= 1)).all()
    summ = sl.summary()
    assert set(summ.cell_type) == {"Hepatocytes", "Myeloid"}
    assert (summ.roc_auc_mean > 0.8).all()
    # every senescent training cell is called senescent by construction
    lab = adata.obs.senlearner_label == "senescent"
    assert adata.obs.loc[lab, "senlearner_senescent"].all()


def test_shap(data):
    adata, sig = data
    adata = adata.copy()
    sl = SenLearner(signature_genes=sig, min_class_size=10)
    sl.fit_predict(adata, cell_types=["Hepatocytes"])
    df = sl.shap(adata, "Hepatocytes", max_background=200)
    assert df.shape[1] == len(sl.results_["Hepatocytes"].genes)
    assert np.isfinite(df.to_numpy()).all()
