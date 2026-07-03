"""
evaluation.py
=============
Stratified k-fold cross-validation and clinical performance metrics for
the TAN sepsis classifier, plus the visualisations required by the
project brief (missing-value heatmap, feature importance, confusion
matrix, ROC curve, precision-recall curve).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")  # headless-safe backend for servers / CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

import config
from preprocessing import discretize_features
from tan_model import TANModel
from utils import geometric_mean, get_logger, safe_divide

logger = get_logger(__name__)


@dataclass
class FoldMetrics:
    """Metrics computed on a single cross-validation fold."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    sensitivity: float
    specificity: float
    g_mean: float
    confusion: np.ndarray


@dataclass
class CrossValidationResult:
    """Aggregated results across all cross-validation folds."""

    fold_metrics: list[FoldMetrics] = field(default_factory=list)
    out_of_fold_true: np.ndarray = field(default_factory=lambda: np.array([]))
    out_of_fold_proba: np.ndarray = field(default_factory=lambda: np.array([]))
    out_of_fold_pred: np.ndarray = field(default_factory=lambda: np.array([]))

    def summary(self) -> pd.DataFrame:
        """Return mean +/- std of every metric across folds.

        Returns:
            A one-row-per-metric DataFrame with ``mean`` and ``std``
            columns.
        """
        records = []
        for metric_name in ("accuracy", "precision", "recall", "f1",
                             "roc_auc", "sensitivity", "specificity", "g_mean"):
            values = [getattr(m, metric_name) for m in self.fold_metrics]
            records.append({
                "metric": metric_name,
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            })
        return pd.DataFrame(records)


def _compute_fold_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> FoldMetrics:
    """Compute the full clinical metric suite for one fold.

    Args:
        y_true: Ground-truth binary labels.
        y_pred: Predicted binary labels.
        y_proba: Predicted probability of the positive class.

    Returns:
        A populated :class:`FoldMetrics` instance.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    sensitivity = safe_divide(tp, tp + fn)  # a.k.a. recall
    specificity = safe_divide(tn, tn + fp)
    g_mean = geometric_mean(sensitivity, specificity)

    roc_auc = (
        roc_auc_score(y_true, y_proba)
        if len(np.unique(y_true)) > 1
        else float("nan")
    )

    return FoldMetrics(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        roc_auc=roc_auc,
        sensitivity=sensitivity,
        specificity=specificity,
        g_mean=g_mean,
        confusion=cm,
    )


def stratified_cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = config.N_CV_FOLDS,
    random_state: int = config.RANDOM_STATE,
) -> CrossValidationResult:
    """Run stratified k-fold cross-validation for the TAN classifier.

    Discretisation bin edges are fit on each fold's training split only
    (never on the held-out fold) to avoid data leakage, mirroring proper
    experimental practice for the paper's evaluation methodology.

    Args:
        X: Feature matrix of *continuous* (pre-discretisation) biomarker
            values for the selected features.
        y: Binary target vector.
        n_splits: Number of stratified folds.
        random_state: Seed for fold shuffling.

    Returns:
        A :class:`CrossValidationResult` with per-fold metrics and
        concatenated out-of-fold predictions (for ROC/PR plotting).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    result = CrossValidationResult()

    oof_true, oof_proba, oof_pred = [], [], []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        train_df = X_train.copy()
        train_df[config.TARGET_COLUMN] = y_train.values
        train_disc, bin_edges = discretize_features(train_df, list(X.columns))

        test_disc, _ = discretize_features(
            X_test.copy(), list(X.columns), bin_edges=bin_edges
        )

        model = TANModel()
        model.fit(train_disc)

        y_proba = model.predict_proba(test_disc)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        fold_metrics = _compute_fold_metrics(y_test.to_numpy(), y_pred, y_proba)
        result.fold_metrics.append(fold_metrics)

        oof_true.extend(y_test.to_numpy())
        oof_proba.extend(y_proba)
        oof_pred.extend(y_pred)

        logger.info(
            "Fold %d/%d -> Acc=%.3f Prec=%.3f Rec=%.3f F1=%.3f AUC=%.3f "
            "Sens=%.3f Spec=%.3f G-Mean=%.3f",
            fold_idx, n_splits, fold_metrics.accuracy, fold_metrics.precision,
            fold_metrics.recall, fold_metrics.f1, fold_metrics.roc_auc,
            fold_metrics.sensitivity, fold_metrics.specificity, fold_metrics.g_mean,
        )

    result.out_of_fold_true = np.array(oof_true)
    result.out_of_fold_proba = np.array(oof_proba)
    result.out_of_fold_pred = np.array(oof_pred)
    return result


# --------------------------------------------------------------------------
# Visualisations
# --------------------------------------------------------------------------

def plot_missing_value_heatmap(df: pd.DataFrame, save_path=config.OUTPUT_DIR / "missing_values_heatmap.png") -> None:
    """Save a heatmap visualising the location of missing values.

    Args:
        df: DataFrame to inspect (typically the raw, pre-imputation data).
        save_path: Output PNG path.
    """
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap="viridis", yticklabels=False)
    plt.title("Missing Value Heatmap")
    plt.xlabel("Columns")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Saved missing value heatmap to %s", save_path)


def plot_feature_importance(
    ranking: pd.DataFrame, save_path=config.OUTPUT_DIR / "feature_importance.png"
) -> None:
    """Save a bar chart of biomarker mutual-information importance.

    Args:
        ranking: Output of
            ``feature_selection.rank_features_by_mutual_information``.
        save_path: Output PNG path.
    """
    plt.figure(figsize=(9, 5))
    sns.barplot(
        data=ranking, x="mutual_information", y="feature", hue="feature",
        palette="viridis", legend=False,
    )
    plt.title("Biomarker Importance (Mutual Information)")
    plt.xlabel("Mutual Information Score")
    plt.ylabel("Biomarker")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Saved feature importance chart to %s", save_path)


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray,
    save_path=config.OUTPUT_DIR / "confusion_matrix.png",
) -> None:
    """Save a labelled confusion-matrix heatmap.

    Args:
        y_true: Ground-truth labels (out-of-fold).
        y_pred: Predicted labels (out-of-fold).
        save_path: Output PNG path.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Sepsis", "Sepsis"], yticklabels=["No Sepsis", "Sepsis"],
    )
    plt.title("Confusion Matrix (Out-of-Fold Predictions)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Saved confusion matrix to %s", save_path)


def plot_roc_curve(
    y_true: np.ndarray, y_proba: np.ndarray,
    save_path=config.OUTPUT_DIR / "roc_curve.png",
) -> float:
    """Save an ROC curve and return the AUC.

    Args:
        y_true: Ground-truth labels (out-of-fold).
        y_proba: Predicted positive-class probabilities (out-of-fold).
        save_path: Output PNG path.

    Returns:
        The area under the ROC curve.
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc_value = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2,
              label=f"ROC curve (AUC = {roc_auc_value:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve -- TAN Sepsis Classifier")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Saved ROC curve to %s (AUC=%.3f)", save_path, roc_auc_value)
    return float(roc_auc_value)


def plot_precision_recall_curve(
    y_true: np.ndarray, y_proba: np.ndarray,
    save_path=config.OUTPUT_DIR / "precision_recall_curve.png",
) -> None:
    """Save a precision-recall curve.

    Args:
        y_true: Ground-truth labels (out-of-fold).
        y_proba: Predicted positive-class probabilities (out-of-fold).
        save_path: Output PNG path.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_proba)

    plt.figure(figsize=(6, 6))
    plt.plot(recall, precision, color="teal", lw=2)
    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve -- TAN Sepsis Classifier")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Saved precision-recall curve to %s", save_path)
