"""
utils.py
========
Cross-cutting reusable helpers: logging configuration, artifact
serialisation and small numerical utilities shared by every module.
Keeping these here avoids duplicated boilerplate (DRY principle).
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np

import config


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger configured to write to console and file.

    The logger is idempotent: calling this repeatedly for the same module
    name will not attach duplicate handlers.

    Args:
        name: Usually ``__name__`` of the calling module.

    Returns:
        A configured :class:`logging.Logger` instance.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(config.LOG_LEVEL)
    formatter = logging.Formatter(config.LOG_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def save_artifact(obj: Any, path: Path) -> None:
    """Persist a Python object to disk using pickle.

    Args:
        obj: Any picklable Python object (model, dict of bin edges, etc.).
        path: Destination file path. Parent directories are created if
            missing.

    Raises:
        OSError: If the file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "wb") as fh:
            pickle.dump(obj, fh)
    except OSError as exc:
        raise OSError(f"Failed to save artifact to {path}: {exc}") from exc


def load_artifact(path: Path) -> Any:
    """Load a previously pickled Python object from disk.

    Args:
        path: Path to a ``.pkl`` file created by :func:`save_artifact`.

    Returns:
        The deserialised Python object.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Artifact not found at {path}. Run main.py to train the "
            "model before calling predict.py."
        )
    with open(path, "rb") as fh:
        return pickle.load(fh)


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide two numbers, returning ``default`` instead of raising on
    division by zero.

    Args:
        numerator: Numerator value.
        denominator: Denominator value.
        default: Value returned when ``denominator`` is zero.

    Returns:
        ``numerator / denominator`` or ``default``.
    """
    if denominator == 0:
        return default
    return numerator / denominator


def geometric_mean(sensitivity: float, specificity: float) -> float:
    """Compute the G-Mean metric: ``sqrt(sensitivity * specificity)``.

    G-Mean is particularly informative for imbalanced clinical datasets
    because it penalises models that achieve high accuracy purely by
    favouring the majority class.

    Args:
        sensitivity: True positive rate (recall).
        specificity: True negative rate.

    Returns:
        The geometric mean of sensitivity and specificity, in ``[0, 1]``.
    """
    return float(np.sqrt(max(sensitivity, 0.0) * max(specificity, 0.0)))
