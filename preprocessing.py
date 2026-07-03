"""
preprocessing.py
=================
All data-cleaning, imputation, label-derivation, encoding and
discretisation logic for the Sepsis CDSS pipeline.

Imputation strategy
--------------------
The reference paper imputes missing vitals using a Left-Center-Right (LCR)
strategy that exploits the *temporal ordering* of repeated measurements
per patient (e.g. filling a missing reading using the nearest earlier and
later readings for that same patient). ``Sepsis_Dataset.xlsx`` is
cross-sectional -- exactly one row per patient with no repeated
timestamps -- so there is no "left" or "right" neighbour in time to
interpolate from. Applying LCR here would be technically impossible and
scientifically meaningless.

Consequently this module:
    1. Programmatically checks for a longitudinal structure
       (``data_loader.is_longitudinal``).
    2. If longitudinal data is detected, applies LCR imputation.
    3. Otherwise (as is the case for the provided file) falls back to
       median imputation for continuous biomarkers and mode imputation
       for categoricals -- the standard, defensible choice for
       cross-sectional clinical data, and robust to the outliers/skew
       typically seen in vitals.

Label derivation
-----------------
``Sepsis_Flag`` in the raw file is constant ("No" for all rows) and
cannot be used as a supervised target. A transparent, clinically
motivated proxy label is derived instead using SIRS criteria (available
subset: temperature, heart rate, WBC count) combined with a
hypoperfusion / hypotension check (lactate, blood pressure), broadly
mirroring the SIRS + organ-dysfunction logic behind the Sepsis-3
consensus definition. This is documented, auditable, and clearly
flagged everywhere it is used -- it is a stand-in for a true clinical
adjudication, not a claim of diagnostic validity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

import config
from data_loader import is_longitudinal
from utils import get_logger

logger = get_logger(__name__)


@dataclass
class PreprocessingReport:
    """Container summarising every preprocessing decision taken, so the
    pipeline output is auditable rather than a black box.
    """

    missing_value_counts: pd.Series
    missing_value_percent: pd.Series
    invalid_value_counts: dict[str, int] = field(default_factory=dict)
    duplicates_removed: int = 0
    imputation_strategy: str = ""
    label_positive_rate: float = 0.0
    label_positive_count: int = 0
    label_negative_count: int = 0


def analyze_missing_values(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Compute per-column missing-value counts and percentages.

    Args:
        df: Input DataFrame.

    Returns:
        A tuple ``(counts, percentages)`` of pandas Series indexed by
        column name.
    """
    counts = df.isnull().sum()
    percentages = (counts / len(df) * 100).round(2)
    logger.info("Missing value analysis:\n%s", counts.to_string())
    return counts, percentages


def flag_invalid_values(
    df: pd.DataFrame, valid_ranges: dict[str, tuple[float, float]] = config.VALID_RANGES
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace physiologically impossible values with NaN.

    Values outside clinically plausible ranges (e.g. negative WBC count,
    negative lactate) almost certainly represent data-entry errors rather
    than real measurements, so they are treated as missing and imputed
    downstream rather than being fed to the model as-is.

    Args:
        df: Input DataFrame (not modified in place).
        valid_ranges: Mapping of column name -> ``(min, max)`` bounds.

    Returns:
        A tuple of ``(cleaned_df, counts_of_invalid_values_per_column)``.
    """
    df = df.copy()
    invalid_counts: dict[str, int] = {}
    for column, (low, high) in valid_ranges.items():
        if column not in df.columns:
            continue
        mask = (df[column] < low) | (df[column] > high)
        n_invalid = int(mask.sum())
        if n_invalid:
            logger.warning(
                "Column '%s': found %d value(s) outside valid range "
                "(%s, %s); marking as missing.", column, n_invalid, low, high,
            )
            df.loc[mask, column] = np.nan
        invalid_counts[column] = n_invalid
    return df, invalid_counts


def remove_duplicate_records(
    df: pd.DataFrame, id_column: str = config.ID_COLUMN
) -> tuple[pd.DataFrame, int]:
    """Remove exact duplicate rows and duplicate patient IDs.

    Args:
        df: Input DataFrame.
        id_column: Name of the patient identifier column.

    Returns:
        A tuple of ``(deduplicated_df, n_removed)``.
    """
    before = len(df)
    df = df.drop_duplicates()
    if id_column in df.columns:
        df = df.drop_duplicates(subset=[id_column], keep="first")
    n_removed = before - len(df)
    if n_removed:
        logger.info("Removed %d duplicate record(s).", n_removed)
    return df.reset_index(drop=True), n_removed


def impute_missing_values(
    df: pd.DataFrame,
    numeric_columns: list[str] = config.NUMERIC_FEATURES,
    categorical_columns: list[str] = config.CATEGORICAL_FEATURES,
) -> tuple[pd.DataFrame, str]:
    """Impute missing values, choosing the strategy based on whether the
    data is longitudinal (repeated per-patient timestamps) or
    cross-sectional.

    * Longitudinal data -> Left-Center-Right (LCR) imputation, matching
      the reference paper.
    * Cross-sectional data -> median imputation for numeric columns and
      mode imputation for categorical columns.

    Args:
        df: Input DataFrame (post invalid-value flagging).
        numeric_columns: Continuous biomarker columns to impute.
        categorical_columns: Categorical columns to impute.

    Returns:
        A tuple of ``(imputed_df, strategy_description)``.
    """
    df = df.copy()
    longitudinal = is_longitudinal(df)

    if longitudinal:
        strategy = "Left-Center-Right (LCR) imputation"
        df = _lcr_impute(df, numeric_columns)
    else:
        strategy = "Median imputation (numeric) / Mode imputation (categorical)"
        for col in numeric_columns:
            if col in df.columns and df[col].isnull().any():
                median_value = df[col].median()
                df[col] = df[col].fillna(median_value)
                logger.info("Imputed '%s' missing values with median=%.3f",
                            col, median_value)

    for col in categorical_columns:
        if col in df.columns and df[col].isnull().any():
            mode_value = df[col].mode(dropna=True)
            fill_value = mode_value.iloc[0] if not mode_value.empty else "Unknown"
            df[col] = df[col].fillna(fill_value)
            logger.info("Imputed '%s' missing values with mode='%s'",
                        col, fill_value)

    logger.info("Imputation strategy applied: %s", strategy)
    return df, strategy


def _lcr_impute(df: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    """Left-Center-Right imputation for longitudinal (multi-timestamp)
    patient records, as described in the reference paper.

    For each patient, a missing value at a given timestamp is imputed
    using the average of the nearest valid "left" (earlier) and "right"
    (later) observations for that same patient/column. If only one side
    is available it is used directly ("center" fallback); if neither
    side is available the column median across the whole cohort is used
    as a last resort.

    Args:
        df: DataFrame containing an ``ID_COLUMN`` and a ``DATE_COLUMN``
            (used to establish temporal order within each patient).
        numeric_columns: Columns to impute.

    Returns:
        The DataFrame with LCR-imputed numeric columns.
    """
    df = df.sort_values([config.ID_COLUMN, config.DATE_COLUMN]).copy()

    def _impute_group(group: pd.DataFrame) -> pd.DataFrame:
        for col in numeric_columns:
            if col not in group.columns:
                continue
            left = group[col].ffill()
            right = group[col].bfill()
            center = (left + right) / 2.0
            group[col] = group[col].fillna(center).fillna(left).fillna(right)
        return group

    df = df.groupby(config.ID_COLUMN, group_keys=False).apply(_impute_group)

    # Last-resort fallback: any value still missing (patient had zero
    # valid readings for a column) is filled with the cohort median.
    for col in numeric_columns:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    return df


def derive_sepsis_label(df: pd.DataFrame) -> pd.DataFrame:
    """Derive a clinically motivated proxy sepsis label.

    Applies SIRS criteria (temperature, heart rate, WBC count -- the
    respiratory-rate criterion is unavailable in this dataset) combined
    with an organ-dysfunction / hypoperfusion check (lactate, blood
    pressure) to flag patients as sepsis-positive.

    A patient is labelled positive when:
        (SIRS criteria met >= :data:`config.SIRS_MIN_CRITERIA`) AND
        (lactate >= threshold OR systolic BP <= threshold OR
         diastolic BP <= threshold)

    Args:
        df: Cleaned DataFrame containing the numeric biomarker columns.

    Returns:
        The DataFrame with an added integer column
        :data:`config.TARGET_COLUMN` (0 = no sepsis, 1 = sepsis).
    """
    df = df.copy()

    sirs_score = (
        ((df["Temperature_C"] > config.SIRS_TEMP_HIGH)
         | (df["Temperature_C"] < config.SIRS_TEMP_LOW)).astype(int)
        + (df["Heart_Rate"] > config.SIRS_HR_HIGH).astype(int)
        + ((df["WBC_Count"] > config.SIRS_WBC_HIGH)
           | (df["WBC_Count"] < config.SIRS_WBC_LOW)).astype(int)
    )

    organ_dysfunction = (
        (df["Lactate_mmol_L"] >= config.ORGAN_DYSFUNCTION_LACTATE)
        | (df["BP_Systolic"] <= config.ORGAN_DYSFUNCTION_SBP)
        | (df["BP_Diastolic"] <= config.ORGAN_DYSFUNCTION_DBP)
    )

    label = ((sirs_score >= config.SIRS_MIN_CRITERIA) & organ_dysfunction).astype(int)
    df[config.TARGET_COLUMN] = label

    positive_rate = float(label.mean())
    logger.info(
        "Derived proxy sepsis label: %d positive / %d negative (%.1f%% prevalence)",
        int(label.sum()), int((label == 0).sum()), positive_rate * 100,
    )
    return df


def encode_categorical_variables(
    df: pd.DataFrame, categorical_columns: list[str] = config.CATEGORICAL_FEATURES
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Label-encode categorical columns for downstream discretisation.

    Args:
        df: Input DataFrame.
        categorical_columns: Columns to encode.

    Returns:
        A tuple of ``(encoded_df, fitted_encoders)`` where
        ``fitted_encoders`` maps column name -> fitted
        :class:`~sklearn.preprocessing.LabelEncoder`, so that the same
        mapping can be reapplied at prediction time.
    """
    df = df.copy()
    encoders: dict[str, LabelEncoder] = {}
    for col in categorical_columns:
        if col not in df.columns:
            continue
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col].astype(str))
        encoders[col] = encoder
        logger.info("Encoded categorical column '%s' -> classes: %s",
                    col, list(encoder.classes_))
    return df, encoders


def discretize_features(
    df: pd.DataFrame,
    columns: list[str],
    n_bins: int = config.N_BINS,
    strategy: str = config.DISCRETIZATION_STRATEGY,
    bin_edges: dict[str, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Discretise continuous columns into categorical bins.

    Tree-Augmented Naive Bayes (like all standard discrete Bayesian
    Networks) models joint and conditional probability *tables* over
    categorical states. Continuous z-score/min-max scaling -- appropriate
    for distance- or gradient-based models -- is therefore NOT the right
    transform here: scaling would still leave a continuous variable that
    pgmpy cannot build a CPD over. Discretisation is the "scaling" step
    that is actually appropriate for this model family.

    Args:
        df: Input DataFrame.
        columns: Continuous columns to discretise.
        n_bins: Number of bins per column.
        strategy: ``'quantile'`` (equal-frequency) or ``'uniform'``
            (equal-width) binning.
        bin_edges: Optional precomputed bin edges (as produced by a prior
            call's return value) to reuse at inference time instead of
            refitting quantiles on new data.

    Returns:
        A tuple of ``(discretized_df, bin_edges)`` where ``bin_edges``
        maps column name -> array of bin boundaries, to be reused when
        discretising new patient data in ``predict.py``.
    """
    df = df.copy()
    fitted_edges: dict[str, np.ndarray] = {}

    for col in columns:
        if col not in df.columns:
            continue

        if bin_edges is not None and col in bin_edges:
            edges = bin_edges[col]
        elif strategy == "quantile":
            quantiles = np.linspace(0, 1, n_bins + 1)
            edges = np.unique(df[col].quantile(quantiles).to_numpy())
        else:
            edges = np.linspace(df[col].min(), df[col].max(), n_bins + 1)

        if len(edges) < 3:
            # Degenerate case (near-constant column): fall back to a
            # single midpoint split so pd.cut still produces >=2 bins.
            edges = np.array([df[col].min() - 1e-9, df[col].median(),
                               df[col].max() + 1e-9])

        fitted_edges[col] = edges
        labels = [f"bin_{i}" for i in range(len(edges) - 1)]
        df[col] = pd.cut(
            df[col], bins=edges, labels=labels, include_lowest=True, duplicates="drop"
        ).astype(str)

    logger.info("Discretised %d column(s) using '%s' strategy with %d bins.",
                len(columns), strategy, n_bins)
    return df, fitted_edges


def run_full_preprocessing(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, PreprocessingReport]:
    """Run the complete preprocessing sequence and return both the
    cleaned DataFrame and an auditable report of every step performed.

    Sequence: missing-value analysis -> invalid-value flagging ->
    duplicate removal -> imputation -> proxy label derivation.

    Note: categorical encoding and discretisation are handled separately
    (see :func:`encode_categorical_variables` and
    :func:`discretize_features`) because they need to be fit on the
    training data only and then reapplied consistently at inference time.

    Args:
        df: Raw DataFrame as returned by ``data_loader.load_dataset``.

    Returns:
        A tuple of ``(cleaned_df, PreprocessingReport)``.
    """
    counts, percentages = analyze_missing_values(df)

    df, invalid_counts = flag_invalid_values(df)
    df, n_duplicates = remove_duplicate_records(df)
    df, imputation_strategy = impute_missing_values(df)
    df = derive_sepsis_label(df)

    report = PreprocessingReport(
        missing_value_counts=counts,
        missing_value_percent=percentages,
        invalid_value_counts=invalid_counts,
        duplicates_removed=n_duplicates,
        imputation_strategy=imputation_strategy,
        label_positive_rate=float(df[config.TARGET_COLUMN].mean()),
        label_positive_count=int(df[config.TARGET_COLUMN].sum()),
        label_negative_count=int((df[config.TARGET_COLUMN] == 0).sum()),
    )
    return df, report
