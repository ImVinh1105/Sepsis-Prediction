"""
config.py
=========
Centralised configuration for the Sepsis Clinical Decision Support System
(CDSS). Every module imports its constants from here so that paths,
thresholds and hyper-parameters are defined exactly once (DRY principle).

Notes on the source dataset
----------------------------
The provided ``Sepsis_Dataset.xlsx`` is a *cross-sectional* EMR extract
(one row per patient, no repeated time-stamped observations per patient).
Because of this it does NOT match the longitudinal, multi-timestamp
structure that the reference paper's Left-Center-Right (LCR) imputation
strategy was designed for. The pipeline therefore documents this decision
explicitly in ``preprocessing.py`` and falls back to a clinically
justified median/mode imputation strategy instead.

The dataset's original ``Sepsis_Flag`` column is degenerate (100% "No"),
so it cannot serve as a supervised learning target. As agreed with the
project owner, a clinically-grounded proxy label is derived from SIRS
(Systemic Inflammatory Response Syndrome) criteria combined with a
hypoperfusion / hypotension organ-dysfunction check (Sepsis-3 inspired).
This is implemented in ``preprocessing.derive_sepsis_label`` and is fully
transparent and auditable -- it is NOT a black-box relabelling.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Project paths
# --------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
OUTPUT_DIR: Path = BASE_DIR / "outputs"
MODEL_DIR: Path = BASE_DIR / "models"
LOG_DIR: Path = BASE_DIR / "logs"

RAW_DATA_PATH: Path = DATA_DIR / "Sepsis_Dataset.xlsx"

for _dir in (DATA_DIR, OUTPUT_DIR, MODEL_DIR, LOG_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
RANDOM_STATE: int = 42

# --------------------------------------------------------------------------
# Column roles
# --------------------------------------------------------------------------
ID_COLUMN: str = "Patient_ID"
DATE_COLUMN: str = "Admission_Date"
TARGET_COLUMN_RAW: str = "Sepsis_Flag"          # original (degenerate) label
TARGET_COLUMN: str = "Sepsis_Label"             # derived proxy label (0/1)

# Continuous clinical biomarkers used for modelling.
NUMERIC_FEATURES: list[str] = [
    "Temperature_C",
    "BP_Systolic",
    "BP_Diastolic",
    "Heart_Rate",
    "WBC_Count",
    "Lactate_mmol_L",
]

# Categorical / administrative columns present in the raw file.
CATEGORICAL_FEATURES: list[str] = ["Ward"]

# Columns that carry no clinical / physiological signal and are excluded
# from modelling to avoid spurious correlations on a small sample
# (data-leakage-by-identifier risk). Kept only for audit trails.
NON_PREDICTIVE_COLUMNS: list[str] = ["Doctor_On_Duty"]

# --------------------------------------------------------------------------
# Physiologically valid ranges used for invalid-value detection.
# Values outside these ranges are treated as data-entry errors (NOT real
# measurements) and are set to NaN prior to imputation.
# --------------------------------------------------------------------------
VALID_RANGES: dict[str, tuple[float, float]] = {
    "Temperature_C": (25.0, 45.0),
    "BP_Systolic": (40.0, 260.0),
    "BP_Diastolic": (20.0, 180.0),
    "Heart_Rate": (20.0, 250.0),
    "WBC_Count": (0.0, 50.0),       # x10^9/L
    "Lactate_mmol_L": (0.0, 20.0),  # mmol/L
}

# --------------------------------------------------------------------------
# SIRS / Sepsis-3 inspired proxy-label thresholds
# --------------------------------------------------------------------------
SIRS_TEMP_HIGH: float = 38.0
SIRS_TEMP_LOW: float = 36.0
SIRS_HR_HIGH: float = 90.0
SIRS_WBC_HIGH: float = 12.0
SIRS_WBC_LOW: float = 4.0
SIRS_MIN_CRITERIA: int = 2  # >=2 of 3 available SIRS criteria

ORGAN_DYSFUNCTION_LACTATE: float = 2.0
ORGAN_DYSFUNCTION_SBP: float = 90.0
ORGAN_DYSFUNCTION_DBP: float = 60.0

# --------------------------------------------------------------------------
# Discretisation (Bayesian Networks require discrete/categorical states)
# --------------------------------------------------------------------------
N_BINS: int = 3
BIN_LABELS: list[str] = ["low", "medium", "high"]
DISCRETIZATION_STRATEGY: str = "quantile"  # 'quantile' or 'uniform'

# --------------------------------------------------------------------------
# Feature selection
# --------------------------------------------------------------------------
FEATURE_SELECTION_METHOD: str = "mutual_information"
TOP_K_FEATURES: int = 5

# --------------------------------------------------------------------------
# Model / evaluation
# --------------------------------------------------------------------------
N_CV_FOLDS: int = 5
BAYESIAN_ESTIMATOR_PRIOR: str = "BDeu"
BDEU_EQUIVALENT_SAMPLE_SIZE: float = 10.0

MODEL_ARTIFACT_PATH: Path = MODEL_DIR / "tan_sepsis_model.pkl"
BIN_EDGES_ARTIFACT_PATH: Path = MODEL_DIR / "bin_edges.pkl"
FEATURE_LIST_ARTIFACT_PATH: Path = MODEL_DIR / "selected_features.pkl"

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
LOG_FILE: Path = LOG_DIR / "cdss_pipeline.log"
LOG_LEVEL: str = "INFO"
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
