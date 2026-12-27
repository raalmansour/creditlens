# CreditLens | Explainable Corporate Financial Distress Prediction

A reproducible machine-learning portfolio prototype comparing statistical and boosted-tree classifiers for **one-year corporate bankruptcy prediction**. It demonstrates credit-risk-related analytical skills with a historical public dataset; it is not a lending decision system or a calibrated probability-of-default model.

## Power BI Dashboard

![CreditLens Dashboard](powerbi/dashboard.png)

## Findings

The held-out test partition contains **1,170 records**, including 81 bankruptcies. Thresholds were fixed on the validation partition before test evaluation. Average precision (AP) summarizes the precision–recall curve; it is distinct from accuracy.

| Model | Accuracy | Average precision | ROC-AUC | Recall | Precision | F2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 93.1% | 0.069 | 0.500 | 0.0% | 0.0% | 0.000 |
| Logistic regression | 89.7% | 0.452 | 0.875 | 65.4% | 36.6% | 0.565 |
| XGBoost | 93.4% | 0.745 | 0.944 | 77.8% | 51.6% | 0.706 |

**XGBoost**, selected by validation AP, detected 63 of 81 historical bankruptcy cases; 18 were missed and 59 non-bankrupt records were flagged. The majority baseline has misleadingly high accuracy but detects none of the bankruptcies.

![Precision-recall and ROC curves](reports/figures/02_discrimination.png)

![Held-out test confusion matrices](reports/figures/03_confusion.png)

## Dataset and EDA

Source: Tomczak, S. (2016), *Polish Companies Bankruptcy*, UCI Machine Learning Repository, [DOI 10.24432/C5F600](https://doi.org/10.24432/C5F600), CC BY 4.0. [Dataset documentation](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data). The supplied `5year.arff` file describes the one-year prediction horizon.

- 5,910 original financial records, 64 input variables, 410 bankruptcy labels.
- 4,666 missing cells and 2,879 rows with at least one missing ratio.
- 60 exact duplicate records removed, leaving 5,850 records and 408 positive labels (6.97%).
- The source ratios are historically observed values, not synthetic data. Record identifiers are row numbers, not company identifiers.

![Class imbalance and missingness](reports/figures/01_data_quality.png)

![Training-only exploratory analysis](reports/figures/06_training_eda.png)

## Method

1. Parse ARFF, verify schema and labels, replace invalid infinite values with missing values, and remove exact duplicate records **before** splitting. Reject conflicting labels on identical supplied predictors.
2. Exclude Attr24 because the timing of the three-year gross-profit measure is ambiguous. Map original fields to descriptive names and derive negative-working-capital, negative-equity, operating-loss, and missing-ratio-count indicators; 67 final predictors.
3. Split with stratification and seed 42: training 3,510 (245 positives), validation 1,170 (82 positives), test 1,170 (81 positives). Fit preprocessing only on training.
4. Fit majority baseline; balanced logistic regression with median imputation, train-fitted percentile clipping and standardization; and class-weighted XGBoost with native missing-value handling.
5. Choose each trained model's threshold by maximizing validation F2 (recall weighted more than precision). Select model by validation AP, not test metrics. Report held-out outcomes.
6. Compute XGBoost TreeSHAP feature contributions using the native booster `pred_contribs=True`. Confirm that contributions plus base value reconstruct the margin, and evaluate global and local explanations.

The weighted model outputs are ranking/classification scores, not calibrated estimates of bankruptcy probability. The selected XGBoost threshold is approximately 0.4336, not a business policy.

## Interpretability

The highest global mean absolute TreeSHAP contributors on the held-out partition are operating profit relative to finance costs, sales growth ratio, and quick ratio. They are associations learned by this model; feature importance is not evidence of causation.

![Global TreeSHAP contributions](reports/figures/04_global_shap.png)

The local plot shows the first correctly flagged positive record by source row ID as an illustrative review case. Positive contributions increase the model's log-odds score and negative contributions decrease it.

![Local TreeSHAP explanation](reports/figures/05_local_shap.png)

## Run locally

Python 3.11 or 3.12 recommended.

Windows PowerShell, from the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_analysis.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_analysis.py
.venv/bin/python -m unittest discover -s tests -v
```

The raw file is bundled under the source's open license. To reproduce independently, download the official archive and place `5year.arff` at `data/raw/5year.arff`. Output files are written to `reports/` and fitted models to the ignored `models/` directory. Nine automated checks verify data shape, duplicate removal, splits, feature exclusions, threshold logic, saved predictions and SHAP additivity. Slight numerical differences may occur across library versions or platforms.

## Power BI reporting

The Python pipeline exports clean CSV tables, curves, test predictions, confusion counts and global/local TreeSHAP contributions. See [the Power BI build guide](powerbi/README.md) and theme JSON. The overview dashboard was built in Power BI Desktop.

## Project structure

```
data/raw/5year.arff      Source data (attributed in data/README.md)
src/creditlens.py       Data preparation, training, evaluation and explanations
src/figures.py          Report charts
run_analysis.py        End-to-end entry point
reports/               Actual model results and Power BI-ready CSVs
notebooks/             Walkthrough notebook
tests/                 Automated checks
powerbi/               Dashboard instructions and visual theme
```

## Limitations and next steps

- The dataset is historical and specific to Poland; it cannot establish performance for contemporary Saudi companies. Bankruptcy is a proxy for financial distress, not observed loan default.
- Exact duplicates are removed, but there are no reliable firm IDs or dated observation keys in this file, so entity-level separation and chronological validation cannot be guaranteed.
- The test set contains only 81 positive cases. One random split is not external or temporal validation; repeated stratified validation and external evaluation are useful next steps.
- Weighted scores are uncalibrated, and real business thresholds require validated costs, governance, data privacy and human review. False negatives and false positives remain material.
- SHAP describes model behavior, not causal reasons for bankruptcy.
- Portfolio prototype developed with AI assistance. Review and reproduce the pipeline before presenting it as personal work.

## License and attribution

Source dataset: CC BY 4.0. See [data provenance](data/README.md). Source code and generated plots are included for learning and portfolio demonstration.


