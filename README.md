# Survey Data Preprocessing & Principal Component Analysis

**Academic data mining project | Durgesh Deshmukh**

A reproducible exploratory PCA study on seven measures from a research survey dataset. The goal is to normalize and standardize features, identify possible outliers, reduce dimensionality and quantify how much variation is retained.

## Tools

Python · Pandas · NumPy · scikit-learn · Matplotlib · Jupyter / Google Colab

## Data and workflow

The original coursework used the supplied CSV named `Frankenfield et al. Data for deposit_Jan 2026.csv`, containing 130 records and 74 columns. Seven aggregate measures were selected: PERMA, DSES, SME_affective, SME_behavioral, SME_cognitive, Motivation_intrinsic and Motivation_extrinsic.

1. Select the seven variables and convert them to numeric data. Median-impute the one nonnumeric/missing value.
2. Flag outliers using the 1.5×IQR rule; do not discard observations solely because they are outliers.
3. Demonstrate Min-Max normalization.
4. Standardize the selected variables separately and fit a five-component PCA.
5. Calculate individual and cumulative explained variance and generate an explanatory chart.

## Verified results

The reconstructed pipeline was run on the original supplied CSV; the individual component-variance ratios reproduce the prior coursework output.

| Metric | Result |
| --- | ---: |
| Original data | 130 × 74 |
| Selected features | 7 |
| Missing values after imputation | 0 |
| PCA output | 130 × 5 |
| Feature count reduction | 28.57% |
| Variance retained | 88.80% |

| Principal component | Explained variance |
| --- | ---: |
| PC1 | 32.02% |
| PC2 | 21.68% |
| PC3 | 15.41% |
| PC4 | 10.63% |
| PC5 | 9.06% |

![Explained variance by principal component](assets/explained_variance.png)

The first five components preserve approximately 88.8% of standardized feature variance. The reduction retains all 130 observations, while lowering the feature count from seven to five.

## Reproduce

Place the coursework CSV at `data/survey.csv` (or set a different path):

```bash
python -m pip install -r requirements.txt
python analysis.py --data data/survey.csv --output results --assets assets
```

Open `survey_pca_analysis.ipynb` for the step-by-step workflow. In Colab, upload the CSV and `analysis.py`, then adjust the data path.

The repository includes aggregate results, a regenerated variance chart and the author's original coursework chart. No respondent-level data or identifiers are included. The original public deposit landing page could not be verified; obtain the original coursework data from its authorized source before running, and confirm its terms before redistributing.

## Scope

This is an unsupervised dimensionality-reduction study, not a prediction model, causal analysis or survey-population conclusion. PCA scores are not a substitute for an interpretation of individual survey measures. The code was reconstructed from recorded coursework methods; the numeric outputs above were independently reproduced on the supplied data. Excel and SQL were not used.
