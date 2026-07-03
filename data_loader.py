"""
data_loader.py
==============
Responsible for loading the raw EMR Excel export and performing a light
schema validation pass. All I/O concerns live here so the rest of the
pipeline can assume a clean, well-typed DataFrame.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import config
from utils import get_logger

logger = get_logger(__name__)


class SchemaValidationError(Exception):
    """Raised when the loaded dataset is missing expected columns."""


def load_dataset(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Load the sepsis EMR dataset from an Excel file.

    Args:
        path: Path to the ``.xlsx`` file. Defaults to
            :data:`config.RAW_DATA_PATH`.

    Returns:
        The raw dataset as a pandas DataFrame, unmodified apart from
        pandas' default type inference.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        SchemaValidationError: If required columns are missing.
        ValueError: If the file exists but cannot be parsed as Excel.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place Sepsis_Dataset.xlsx "
            f"inside the '{config.DATA_DIR}' directory."
        )

    try:
        df = pd.read_excel(path)
    except Exception as exc:  # pragma: no cover - defensive
        raise ValueError(f"Could not read Excel file at '{path}': {exc}") from exc

    logger.info("Loaded dataset with shape %s from %s", df.shape, path)
    _validate_schema(df)
    return df


def _validate_schema(df: pd.DataFrame) -> None:
    """Verify that all expected columns are present in the raw DataFrame.

    Args:
        df: The raw DataFrame returned by :func:`load_dataset`.

    Raises:
        SchemaValidationError: If any required column is missing.
    """
    expected_columns = (
        [config.ID_COLUMN, config.DATE_COLUMN, config.TARGET_COLUMN_RAW]
        + config.NUMERIC_FEATURES
        + config.CATEGORICAL_FEATURES
        + config.NON_PREDICTIVE_COLUMNS
    )
    missing = sorted(set(expected_columns) - set(df.columns))
    if missing:
        raise SchemaValidationError(
            f"Dataset is missing expected column(s): {missing}. "
            f"Found columns: {list(df.columns)}"
        )
    logger.info("Schema validation passed: all %d expected columns present.",
                len(expected_columns))


def is_longitudinal(df: pd.DataFrame, id_column: str = config.ID_COLUMN) -> bool:
    """Detect whether the dataset contains repeated (time-series)
    observations per patient.

    This decides, at run time, whether the paper's Left-Center-Right (LCR)
    imputation strategy is applicable (multiple timestamped rows per
    patient) or whether a cross-sectional imputation strategy is more
    appropriate (one row per patient).

    Args:
        df: The loaded raw DataFrame.
        id_column: Name of the patient identifier column.

    Returns:
        True if any patient ID appears more than once, False otherwise.
    """
    if id_column not in df.columns:
        return False
    duplicated_ids = df[id_column].duplicated().sum()
    longitudinal = duplicated_ids > 0
    logger.info(
        "Longitudinal structure check: %d repeated patient IDs -> "
        "is_longitudinal=%s", duplicated_ids, longitudinal,
    )
    return longitudinal
