# SenLearner

**Interpretable machine learning for identifying senescent cells in single-cell RNA data.**

![SenLearner workflow](docs/senlearner_overview.svg)

Senescent cells are rare, differ from one cell type to the next, and no single marker identifies them reliably. SenLearner is a two-step framework: it derives training labels from a senescence gene signature, then learns a classifier that gives **every cell** a calibrated senescence probability, along with the genes behind each call. It runs separately in each cell type, so senescence is learned in context.

SenLearner was developed for, and used in, the study of cellular senescence in the aging mouse liver:

> Mamde S\*, Li KY\*, Teneche MG\*, et al. *Spatial and epigenetic programs underlie heterogeneous cellular senescence in the aging liver.* bioRxiv (2026). [doi:10.64898/2026.11.18.767706](https://doi.org/10.64898/2026.11.18.767706)

---

## How it works

```
 log-normalised expression (per cell type)
            │
 1. SCORE   │  score each cell for a senescence signature
            │  (control-matched module score; proliferation genes removed)
            ▼
 2. LABEL   │  senescent      = top 10% of scores  AND  ≥1 CDK inhibitor expressed (> 0.5)
            │  non-senescent  = bottom 30% of scores within each sample
            │  everything else stays unlabelled
            ▼
 3. LEARN   │  L1-regularised logistic regression on labelled cells
            │  stratified 5-fold CV (scaling inside each fold: no leakage)
            ▼
 4. SCORE   │  refit on all labelled cells → senescence probability (0–1) for every cell
   ALL      │  threshold = lowest probability among senescent training cells
            ▼
 5. EXPLAIN │  L1 coefficients + SHAP values show which genes drive each prediction
```

**Why per cell type?** A senescent hepatocyte and a senescent T cell look very different. Scoring, labelling, feature selection, training and thresholds are all done within each cell type.

**Why per-sample negatives?** Drawing non-senescent cells from the bottom of each sample, not the pooled distribution, keeps any one sample or batch from dominating the negative class.

**Why a probability, not a label?** Senescence is a spectrum. The model scores every cell, including the unlabelled middle, and the call is made with a cell-type-specific threshold.

### Production model

The default classifier, `LR_L1_moderate`, was selected from a comparison of random forest, gradient boosting, XGBoost and logistic regression variants with stratified 5-fold cross-validation:

<p align="center"><img src="docs/model_selection.png" alt="Model comparison: logistic regression, XGBoost and random forest with hyperparameter tuning" width="380"></p>

```python
LogisticRegression(penalty="l1", C=0.5, solver="saga",
                   class_weight="balanced", max_iter=2500)
```

The L1 penalty keeps the model sparse and readable: each non-zero coefficient is a gene the model relies on.

### Performance in the aging mouse liver

Stratified 5-fold cross-validation of `LR_L1_moderate` in each of seven liver cell types (one dot per fold):

![5-fold cross-validation across liver cell types](docs/cv_performance_liver.png)

ROC-AUC was at least 0.98 in every fold of every cell type, and close to 1.0 for hepatocytes, hepatic stellate cells and endothelial cells. Precision and recall were lowest for cholangiocytes, T cells and B cells, where F1 medians fell to roughly 0.80–0.92.


---

## Installation

```bash
git clone https://github.com/sainathmamde/senlearner.git
cd senlearner
pip install -e .            # add [xgboost] for the full model comparison
```

Requires Python ≥ 3.9, scanpy, scikit-learn, shap.

---

## Quickstart

```python
import scanpy as sc
from senlearner import SenLearner, load_gene_set

adata = sc.read_h5ad("my_data.h5ad")        # adata.X = log-normalised expression
signature = load_gene_set("my_senescence_signature.csv")

sl = SenLearner(
    signature_genes=signature,
    cell_type_key="cell_type",
    sample_key="sample",
)
sl.fit_predict(adata)                        # add compare=True to benchmark all models

sl.summary()                                 # per cell type: CV ROC-AUC, F1, threshold, n genes
adata.obs[["senlearner_prob", "senlearner_senescent"]]

sl.results_["Hepatocytes"].coefficients      # genes kept by the L1 penalty
shap_df = sl.shap(adata, "Hepatocytes")      # per-cell SHAP values
```

A runnable example on simulated data:

```bash
python examples/quickstart.py
```

### Outputs written to `adata.obs`

| column | meaning |
| --- | --- |
| `senescence_score` | signature score used to derive labels |
| `senlearner_label` | training label: `senescent`, `non_senescent` or `unlabeled` |
| `senlearner_prob` | predicted senescence probability (0–1) |
| `senlearner_senescent` | `True` if the probability exceeds the cell-type threshold |

### Key parameters

| parameter | default | description |
| --- | --- | --- |
| `top_frac` | `0.10` | top fraction of scores eligible for a senescent label |
| `bottom_frac` | `0.30` | bottom fraction per sample labelled non-senescent |
| `cdki_genes` | Cdkn1a/1b/1c/2a/2b/2c/2d | CDK inhibitors; at least one must be expressed |
| `cdki_min_expr` | `0.5` | log-normalised expression cutoff for CDK inhibitors |
| `exclude_signature_genes` | Ccnd1, Ccnd2, Ccna2, Ccnb1, Lmnb1 | proliferation genes removed before scoring |
| `exclude_feature_genes` | none | e.g. cell cycle genes to keep out of the model |
| `min_expr`, `min_frac_cells` | `0.1`, `0.01` | feature selection: expressed > 0.1 in ≥ 1% of cells |

---

## Gene signature

SenLearner takes any senescence gene set as its labelling seed. In the liver study we used the 142-gene SDTMC senescence signature. Provide your signature as a text file (one gene per line) or a CSV column and load it with `load_gene_set()`. Gene symbols must match `adata.var_names` (default CDK inhibitor and proliferation lists use mouse symbols; pass human symbols for human data).

The classifier is not limited to the seed list: in the liver, SenLearner probabilities correlated with hundreds to thousands of genes per cell type, most of them outside the signature used to train it.

---

## Run it with AI agents

[scOmicsAgent](https://github.com/sainathmamde/scOmicsAgent) can run SenLearner as a multi-agent workflow (`mode="senescence"`): LLM agents choose the labelling settings for each cell type, train and explain the models, and accept the calls only after independent validation. That validation covers age association, SASP genes outside the signature, spread across samples, QC confounding and proliferation. Cross-validated ROC-AUC is never used as validation, because the training labels come from the signature itself.

---

## Repository layout

```
senlearner/
  labeling.py   signature scoring and training labels
  features.py   per-cell-type feature selection
  models.py     production model, model zoo, leakage-free cross-validation
  explain.py    coefficients and SHAP values
  pipeline.py   SenLearner class: end-to-end, per cell type
examples/quickstart.py
tests/
```

## Citation

If you use SenLearner, please cite the preprint above.

## License

MIT
