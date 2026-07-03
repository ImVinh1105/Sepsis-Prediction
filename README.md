# Sepsis Clinical Decision Support System (CDSS)

A Tree-Augmented Naive Bayes (TAN) Clinical Decision Support System that
estimates a patient's risk of sepsis from EMR vitals, following the
methodology of *"Clinical Decision Support System to Assess the Risk of
Sepsis Using Tree Augmented Bayesian Networks and Electronic Medical
Record Data."*

---

## ⚠️ Important data notes (read first)

Two properties of the supplied `Sepsis_Dataset.xlsx` required documented,
transparent deviations from a literal reading of the paper. Both are
implemented explicitly (not hidden) and are logged/printed every run.

### 1. The dataset is cross-sectional, not time-series
The paper's Left-Center-Right (LCR) imputation strategy interpolates a
missing vital using the nearest earlier/later reading **for the same
patient**. The provided file has exactly **one row per patient** (no
repeated timestamps), so there is no temporal neighbour to interpolate
from. `preprocessing.py`:
- Automatically detects this at run time (`data_loader.is_longitudinal`).
- Uses LCR imputation **only if** repeated per-patient timestamps are
  detected in a future dataset.
- Otherwise falls back to **median imputation** (numeric) / **mode
  imputation** (categorical) -- the standard, defensible choice for
  cross-sectional clinical data that is robust to the skew typically
  seen in vitals like lactate.

As it happens, the supplied file has **zero missing values**, so the
"Missing Value Analysis" step legitimately reports 0% missingness. It
does, however, contain **physiologically impossible negative values**
in `WBC_Count` (4 rows) and `Lactate_mmol_L` (6 rows) -- these are
detected, treated as invalid (converted to `NaN`), and then imputed via
the same strategy.

### 2. The original `Sepsis_Flag` column is unusable as a label
Every one of the 250 rows in the source file has `Sepsis_Flag == "No"`.
A classifier cannot be trained or evaluated against a target with zero
class variance (accuracy would trivially be 100%, AUC undefined). Per
project-owner decision, a **transparent clinical proxy label** is
derived instead (`preprocessing.derive_sepsis_label`), combining:

- **SIRS criteria** (available subset -- temperature, heart rate, WBC
  count; respiratory rate is not present in this dataset):
  `SIRS_score = 1[Temp > 38.0°C or < 36.0°C] + 1[HR > 90 bpm] + 1[WBC > 12 or < 4]`
- **Organ dysfunction / hypoperfusion check** (Sepsis-3 inspired):
  `Lactate ≥ 2.0 mmol/L` OR `Systolic BP ≤ 90` OR `Diastolic BP ≤ 60`

A patient is labelled **sepsis-positive** when `SIRS_score ≥ 2` **AND**
the organ-dysfunction check is true. On this dataset this yields **62
positive / 188 negative cases (24.8% prevalence)** -- a clinically
plausible class balance for an ICU/ER cohort.

**This proxy label is a stand-in for real clinical adjudication.** All
thresholds live in `config.py` and can be replaced immediately with a
real `Sepsis_Flag`/outcome column if one becomes available -- simply
point `config.TARGET_COLUMN` at it and skip `derive_sepsis_label`.

---

## Folder structure

```
sepsis_cdss/
├── config.py               # All paths, thresholds and hyper-parameters
├── utils.py                # Logging, artifact I/O, small numeric helpers
├── data_loader.py           # Excel loading + schema/longitudinality checks
├── preprocessing.py         # Cleaning, imputation, label derivation, discretisation
├── feature_selection.py     # Mutual-information biomarker ranking
├── tan_model.py             # Tree-Augmented Naive Bayes (pgmpy + manual fallback)
├── evaluation.py            # Stratified 5-fold CV, metrics, all plots
├── predict.py                # CLI / API for scoring a new patient
├── main.py                   # Orchestrates the full pipeline end-to-end
├── requirements.txt
├── README.md
├── data/
│   └── Sepsis_Dataset.xlsx
├── models/                   # Persisted model + discretisation artifacts (created by main.py)
│   ├── tan_sepsis_model.pkl
│   ├── bin_edges.pkl
│   └── selected_features.pkl
├── outputs/                  # Generated charts (created by main.py)
│   ├── missing_values_heatmap.png
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── precision_recall_curve.png
└── logs/
    └── cdss_pipeline.log
```

---

## Methodology

| Stage | Technique | Why |
|---|---|---|
| Imputation | Median/mode (cross-sectional) or LCR (auto-detected if longitudinal) | Matches the paper's LCR intent while being honest about this dataset's actual structure |
| Invalid values | Range-based validity check → NaN → imputed | Negative WBC/lactate are impossible, not real low readings |
| Feature selection | Mutual Information | No linearity assumption; the same MI quantity also drives TAN's tree structure, keeping the pipeline coherent end-to-end |
| Discretisation | Quantile binning (3 bins/feature) | Bayesian Networks need discrete state spaces — this is the "scaling" step appropriate for TAN, not z-score/min-max scaling |
| Model | Tree-Augmented Naive Bayes (pgmpy `TreeSearch(estimator_type="tan")` + `DiscreteBayesianEstimator`, BDeu prior) | Matches the reference paper; manual Chow-Liu MST fallback included for robustness |
| Evaluation | Stratified 5-fold CV | Preserves class balance across folds on an imbalanced target; bin edges are refit per-fold-train-split only (no leakage) |

---

## Installation

Requires **Python 3.11+**.

```bash
cd sepsis_cdss
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place your dataset at `data/Sepsis_Dataset.xlsx` (already included in
this package).

---

## Running the pipeline

```bash
python main.py
```

This will:
1. Print a missing-value / invalid-value / imputation / label-prevalence
   report.
2. Print the mutual-information biomarker ranking and top-5 selected
   features.
3. Run stratified 5-fold cross-validation and print per-metric
   mean ± std.
4. Save 5 charts to `outputs/`.
5. Train a final model on the full dataset and save it (+ discretisation
   bin edges + selected feature list) to `models/`.

### Expected console output (abridged, actual numbers from this dataset)

```
--- Missing Value Analysis (raw data) ---
... all columns: 0.0% missing

--- Invalid Value Counts (out-of-range, treated as missing) ---
  WBC_Count: 4 invalid value(s)
  Lactate_mmol_L: 6 invalid value(s)

Duplicates removed: 0
Imputation strategy: Median imputation (numeric) / Mode imputation (categorical)

Derived proxy sepsis label -> Positive: 62 (24.8%) | Negative: 188 (75.2%)

--- Biomarker Importance Ranking (Mutual Information) ---
       feature  mutual_information
    Heart_Rate             0.101326
 Temperature_C             0.095902
     WBC_Count             0.083641
  BP_Diastolic             0.062365
Lactate_mmol_L             0.060301
   BP_Systolic             0.020288

Selected top-5 biomarkers: ['Heart_Rate', 'Temperature_C', 'WBC_Count', 'BP_Diastolic', 'Lactate_mmol_L']

--- Stratified 5-Fold Cross-Validation Results ---
     metric     mean      std
   accuracy    0.792    0.037
  precision    0.616    0.135
     recall    0.467    0.138
         f1    0.519    0.108
    roc_auc    0.805    0.080
sensitivity    0.467    0.138
specificity    0.899    0.046
     g_mean    0.639    0.093

Out-of-fold ROC AUC: 0.807
Model artifacts saved to: models/
Visualisations saved to: outputs/
```

> Recall/sensitivity is modest (~47%) on this small, 250-patient sample —
> expected given the dataset size and the fact that `BP_Systolic`
> contributes little marginal mutual information over the other five
> vitals. Retraining on a larger, real-outcome-labelled cohort will
> likely improve this substantially.

---

## Making a prediction for a new patient

### CLI

```bash
python predict.py \
    --temperature 39.4 \
    --systolic 85 \
    --diastolic 55 \
    --heart-rate 122 \
    --wbc 15.8 \
    --lactate 3.4
```

**Output:**
```
=== Sepsis Risk Prediction ===
Probability of Sepsis : 95.7%
Prediction             : SEPSIS RISK
Confidence             : 95.7%
===============================
```

A low-risk example:
```bash
python predict.py --temperature 36.8 --systolic 118 --diastolic 76 \
    --heart-rate 78 --wbc 8.1 --lactate 1.2
```
```
=== Sepsis Risk Prediction ===
Probability of Sepsis : 0.8%
Prediction             : LOW RISK
Confidence             : 99.2%
===============================
```

### Programmatic

```python
from predict import predict_sepsis_risk

result = predict_sepsis_risk(
    temperature_c=39.4,
    bp_systolic=85,
    bp_diastolic=55,
    heart_rate=122,
    wbc_count=15.8,
    lactate_mmol_l=3.4,
)
print(result.probability_of_sepsis, result.prediction, result.confidence)
```

`predict.py` requires `main.py` to have been run at least once (it loads
the persisted model, bin edges and selected-feature list from `models/`).

---

## Extending to a real dataset

If you obtain a dataset with a genuine outcome label:

1. Set `config.TARGET_COLUMN_RAW` to your label column name.
2. In `preprocessing.run_full_preprocessing`, replace the call to
   `derive_sepsis_label` with a direct rename/cast of your real column
   to `config.TARGET_COLUMN`.
3. If your data has multiple timestamped rows per patient,
   `data_loader.is_longitudinal` will automatically detect this and
   `preprocessing.impute_missing_values` will switch to true LCR
   imputation with no other code changes required.

---

## Code quality

- Python 3.11+, PEP8-compliant, fully type-hinted, Google-style
  docstrings on every public function.
- Modular, single-responsibility files; no duplicated logic (e.g. a
  single `discretize_features` function is reused by training,
  cross-validation and prediction).
- Defensive exception handling on all I/O and model-fitting boundaries
  (`data_loader`, `utils.load_artifact`, `predict._validate_inputs`,
  `tan_model.TANModel` inference fallback to class prior).
- Structured logging to both console and `logs/cdss_pipeline.log`.
