"""Feature selection: keep genes with meaningful expression in a cell type."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from anndata import AnnData

#: Regex patterns for genes excluded as low-quality / technical.
DEFAULT_EXCLUDE_PATTERNS: tuple[str, ...] = (
    r"^mt-", r"^MT-", r"^Rp[sl]\d", r"^RP[SL]\d", r"^Gm\d+$", r"Rik$",
)


def select_features(
    adata: AnnData,
    min_expr: float = 0.1,
    min_frac_cells: float = 0.01,
    exclude_genes: Sequence[str] = (),
    exclude_patterns: Sequence[str] = DEFAULT_EXCLUDE_PATTERNS,
) -> list[str]:
    """Genes expressed above ``min_expr`` in at least ``min_frac_cells`` of cells.

    Cell cycle-associated genes can be passed in ``exclude_genes`` so the model
    does not simply learn proliferation status.
    """
    x = adata.X
    if hasattr(x, "tocsc"):
        frac = np.asarray((x > min_expr).mean(axis=0)).ravel()
    else:
        frac = (np.asarray(x) > min_expr).mean(axis=0)

    keep = frac >= min_frac_cells
    excl = set(exclude_genes)
    pats = [re.compile(p) for p in exclude_patterns]
    genes = [
        g for g, k in zip(adata.var_names, keep)
        if k and g not in excl and not any(p.search(g) for p in pats)
    ]
    if not genes:
        raise ValueError("No genes passed feature selection.")
    return genes
