"""SenLearner quickstart on a small simulated dataset.

Run:  python examples/quickstart.py
Replace `simulate()` with your own log-normalised AnnData to use real data.
"""

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from senlearner import SenLearner


def simulate(n_cells=3000, n_genes=600, seed=0) -> tuple[AnnData, list[str]]:
    rng = np.random.default_rng(seed)
    genes = [f"Gene{i}" for i in range(n_genes - 7)] + [
        "Cdkn1a", "Cdkn1b", "Cdkn2a", "Stat1", "Irf1", "Icam1", "Ccnd1"]
    signature = genes[:40] + ["Cdkn1a", "Cdkn1b", "Stat1", "Irf1", "Icam1"]

    counts = rng.poisson(1.0, size=(n_cells, n_genes)).astype(float)
    senescent = rng.random(n_cells) < 0.12                 # hidden ground truth
    sig_idx = [genes.index(g) for g in signature]
    counts[np.ix_(senescent, sig_idx)] += rng.poisson(2.5, (senescent.sum(), len(sig_idx)))

    adata = AnnData(counts, var=pd.DataFrame(index=genes))
    adata.obs["cell_type"] = rng.choice(["Hepatocytes", "Myeloid"], n_cells, p=[.7, .3])
    adata.obs["sample"] = rng.choice(["young_1", "young_2", "old_1", "old_2"], n_cells)
    adata.obs["truth"] = senescent
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata, signature


if __name__ == "__main__":
    adata, signature = simulate()

    sl = SenLearner(signature_genes=signature, cell_type_key="cell_type",
                    sample_key="sample")
    sl.fit_predict(adata)

    print("\nPer-cell-type summary")
    print(sl.summary().round(3).to_string(index=False))

    print("\nTop genes (hepatocytes, L1 coefficients)")
    print(sl.results_["Hepatocytes"].coefficients.head(10).to_string(index=False))

    acc = (adata.obs.senlearner_senescent == adata.obs.truth).mean()
    print(f"\nAgreement with simulated ground truth: {acc:.1%}")
