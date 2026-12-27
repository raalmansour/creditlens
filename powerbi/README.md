# CreditLens Power BI dashboard build guide

This guide uses measured results from the held-out test set. No simulated or fabricated dashboard numbers. First run the Python pipeline or use the bundled reports. Power BI Desktop is a separate Windows application; the saved overview report is included as CreditLens.pbix.

## 1. Import tables

In Power BI Desktop: Home > Get data > Text/CSV. From `reports/`, import these files individually (choose **Load** after inspecting detected types):

| File | Grain | Use |
| --- | --- | --- |
| model_metrics.csv | One row per model per split | Overview and model comparison |
| class_distribution.csv | One row per stage and class | Data-quality distribution |
| confusion_matrix.csv | Four rows per model | Confusion matrix |
| test_predictions.csv | One row per test record and model | Record-level scores and outcomes |
| shap_global.csv | One row per predictor (XGBoost) | Global feature influence |
| shap_local.csv | One row per test record and feature (XGBoost) | Local explanations |
| missingness.csv | One row per original variable | Data quality |
| test_features.csv | One row per test record | Optional actual feature values |

For decimal-valued measures, confirm data type Decimal number. Keep record_id, actual_label, predicted_label, count and rank as whole numbers. Model and outcome are text. Under View > Themes, browse to `CreditLens.theme.json` to apply the theme. Use separate visuals on each page rather than attempting relationships between unrelated aggregate tables. If Power BI auto-detects incorrect relationships, delete them. Optional record relationship: `test_features[record_id]` (one) to `shap_local[record_id]` (many), single-direction. For this guide's local page, use the record_id from shap_local itself as the single-select slicer.

## 2. Overview page: Model Performance

Page title: **CreditLens | Corporate Distress Analytics**
Subtitle: **Historical Polish corporate records | held-out test, n = 1,170**

1. Add cards using model_metrics[average_precision], [roc_auc], [recall], and [precision]. For all four, add visual filters split = test and model = XGBoost. Set aggregation to Average (single matching row), display AP and ROC-AUC to 3 decimals, recall and precision as percentages.
2. Add a clustered column chart: X-axis model; Y-values average_precision, roc_auc, recall, precision. Filter split = test. Set y-axis range 0 to 1 (or 0 to 100% if formatted as percent).
3. Add a matrix using confusion_matrix. Rows = actual_label; columns = predicted_label; values = sum of count; filter model = XGBoost. Disable totals if distracting. Title: **XGBoost confusion matrix (0 = no bankruptcy / not flagged, 1 = bankrupt / flagged)**.
4. Add a bar chart using shap_global: Y-axis = feature, X-axis = mean_abs_shap. Filter rank <= 10. Sort mean_abs_shap descending. Title: **Top global risk-score drivers (mean absolute TreeSHAP log-odds)**.
5. Add a textual takeaway: **77.8% recall, 51.6% precision, 59 false alarms, 18 misses. Research prototype, not a credit decision system.**

## 3. Data Quality page

- Class distribution donut/bar with class_distribution[actual_label] and records, filter stage = deduplicated; display 5,442 no-bankruptcy and 408 bankruptcy.
- Horizontal bar chart using missingness[feature] and [missing_pct] (already in percentage points, not proportion); Top 10 by missing_pct.
- Add text with original rows 5,910; duplicates removed 60; clean records 5,850; 4,666 missing raw cells. Embed 06_training_eda.png if desired.

## 4. Local Explanation page

Use only XGBoost TreeSHAP results. Add a **single-select** record_id slicer from shap_local; set to 5504 initially. Cards: model_score (Average or max; one record), base_log_odds (Average), and the record ID. Set score to decimal or percentage but label it **uncalibrated model score**, not default probability.

Horizontal bar: Y-axis feature, X-axis sum of shap_log_odds. Use a Top N filter of 10 features by Sum of abs_shap. Conditional data colors: positive orange, negative teal. Show tooltips for feature_value, contribution and abs_shap. If a slicer has more than one case, do not interpret contributions as local; force single select.

Optional record-level table on overview: from test_predictions, filter model = XGBoost; show record_id, actual_label, predicted_label, model_score, outcome. Use outcomes TP, FP, TN, FN.

## 5. Optional DAX measures

For the test_predictions table when filtered to one model, create:

```dax
Test Records = DISTINCTCOUNT(test_predictions[record_id])

True Positives = CALCULATE(COUNTROWS(test_predictions), test_predictions[outcome] = "TP")

False Positives = CALCULATE(COUNTROWS(test_predictions), test_predictions[outcome] = "FP")

False Negatives = CALCULATE(COUNTROWS(test_predictions), test_predictions[outcome] = "FN")

True Negatives = CALCULATE(COUNTROWS(test_predictions), test_predictions[outcome] = "TN")

Recall = DIVIDE([True Positives], [True Positives] + [False Negatives])

Precision = DIVIDE([True Positives], [True Positives] + [False Positives])

F2 = DIVIDE(5 * [Precision] * [Recall], 4 * [Precision] + [Recall])
```

Create each measure separately using Modeling > New measure. Apply a single-model filter; otherwise TP/FP/FN counts pool different models.

## 6. Verification and portfolio

Verify XGBoost on the test set: AP = 0.744601, ROC-AUC = 0.943617, recall = 63/81, precision = 63/122, TP 63, FP 59, FN 18, TN 1,030. Save as `CreditLens.pbix`. Capture a screenshot of the finished Overview page (exclude application chrome/personal details). Only claim Power BI dashboard experience after creating and validating it.

