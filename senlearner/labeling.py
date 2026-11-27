"""Step 1: derive training labels from a senescence gene signature.

For each cell type, every cell is scored for a senescence signature (Seurat
AddModuleScore-style control-matched scoring via ``scanpy.tl.score_genes``).
Cells are then labelled:

* ``senescent``      top ``top_frac`` of scores within the cell type AND express
                     at least one CDK inhibitor above ``cdki_min_expr``
* ``non_senescent``  bottom ``bottom_frac`` of scores within each sample of
                     that cell type (per sample, to limit batch effects)
* ``unlabeled``      everything else
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

SENESCENT = "senescent"
NON_SENESCENT = "non_senescent"
UNLABELED = "unlabeled"

#: CDK inhibitor genes (mouse symbols) used to confirm senescent labels.
DEFAULT_CDKI_GENES: tuple[str, ...] = (
    "Cdkn1a", "Cdkn1b", "Cdkn1c", "Cdkn2a", "Cdkn2b", "Cdkn2c", "Cdkn2d",
)

#: Proliferation-associated genes removed from the signature before scoring.
DEFAULT_PROLIFERATION_GENES: tuple[str, ...] = (
    "Ccnd1", "Ccnd2", "Ccna2", "Ccnb1", "Lmnb1",
)


def load_gene_set(path: str, column: str | None = None) -> list[str]:
    """Read a gene set from a text file (one gene per line) or a CSV column."""
    if path.endswith((".csv", ".tsv")):
        sep = "\t" if path.endswith(".tsv") else ","
        df = pd.read_csv(path, sep=sep)
        col = column or df.columns[0]
        genes = df[col]
    else:
        genes = pd.read_csv(path, header=None)[0]
    return [g.strip() for g in genes.dropna().astype(str) if g.strip()]


def _expr(adata: AnnData, gene: str) -> np.ndarray:
    x = adata[:, gene].X
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    return x.ravel()


def score_signature(
    adata: AnnData,
    genes: Iterable[str],
    cell_type_key: str,
    score_key: str = "senescence_score",
    exclude_genes: Sequence[str] = DEFAULT_PROLIFERATION_GENES,
    random_state: int = 0,
) -> AnnData:
    """Score each cell for the signature, separately within each cell type.

    ``adata.X`` must hold log-normalised expression.
    """
    exclude = set(exclude_genes)
    genes = [g for g in genes if g not in exclude]
    present = [g for g in genes if g in adata.var_names]
    if not present:
        raise ValueError("None of the signature genes are in adata.var_names.")

    scores = pd.Series(np.nan, index=adata.obs_names, dtype=float)
    for ct in adata.obs[cell_type_key].unique():
        sub = adata[adata.obs[cell_type_key] == ct].copy()
        sc.tl.score_genes(sub, gene_list=present, score_name=score_key,
                          random_state=random_state)
        scores.loc[sub.obs_names] = sub.obs[score_key].values
    adata.obs[score_key] = scores.values
    adata.uns.setdefault("senlearner", {})["signature_genes_used"] = present
    return adata


def label_cells(
    adata: AnnData,
    cell_type_key: str,
    sample_key: str,
    score_key: str = "senescence_score",
    label_key: str = "senlearner_label",
    top_frac: float = 0.10,
    bottom_frac: float = 0.30,
    cdki_genes: Sequence[str] = DEFAULT_CDKI_GENES,
    cdki_min_expr: float = 0.5,
) -> AnnData:
    """Assign senescent / non_senescent / unlabeled training labels."""
    if score_key not in adata.obs:
        raise KeyError(f"'{score_key}' not in adata.obs; run score_signature first.")

    cdki = [g for g in cdki_genes if g in adata.var_names]
    if not cdki:
        raise ValueError("None of the CDK inhibitor genes are in adata.var_names.")
    cdki_pos = np.zeros(adata.n_obs, dtype=bool)
    for g in cdki:
        cdki_pos |= _expr(adata, g) > cdki_min_expr

    labels = np.full(adata.n_obs, UNLABELED, dtype=object)
    score = adata.obs[score_key].to_numpy()
    ct = adata.obs[cell_type_key].to_numpy()
    sample = adata.obs[sample_key].to_numpy()

    for c in np.unique(ct):
        in_ct = ct == c
        cutoff_hi = np.quantile(score[in_ct], 1 - top_frac)
        for s in np.unique(sample[in_ct]):
            in_cs = in_ct & (sample == s)
            cutoff_lo = np.quantile(score[in_cs], bottom_frac)
            labels[in_cs & (score <= cutoff_lo)] = NON_SENESCENT
        labels[in_ct & (score >= cutoff_hi) & cdki_pos] = SENESCENT

    adata.obs[label_key] = pd.Categorical(
        labels, categories=[SENESCENT, NON_SENESCENT, UNLABELED])
    return adata
