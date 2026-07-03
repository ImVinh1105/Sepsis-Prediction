"""
main.py
=======
Entry point that orchestrates the full Clinical Decision Support System
(CDSS) pipeline end-to-end:

    1. Load the raw EMR dataset.
    2. Missing-value analysis + heatmap.
    3. Clean invalid values, remove duplicates, impute missing data.
    4. Derive the clinical proxy sepsis label.
    5. Encode categorical variables.
    6. Rank biomarkers by mutual information; select the top-k.
    7. Stratified 5-fold cross-validation of the TAN classifier.
    8. Generate all required visualisations.
    9. Train the final TAN model on the full dataset and persist it,
       together with its discretisation bin edges and selected feature
       list, for later use by ``predict.py``.

Run with:
    python main.py
"""

from __future__ import annotations

import sys

import config
from data_loader import load_dataset
from evaluation import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_missing_value_heatmap,
    plot_precision_recall_curve,
    plot_roc_curve,
    stratified_cross_validate,
)
from feature_selection import rank_features_by_mutual_information, select_top_k_features
from preprocessing import discretize_features, encode_categorical_variables, run_full_preprocessing
from tan_model import TANModel
from utils import get_logger, save_artifact

logger = get_logger(__name__)


def run_pipeline() -> None:
    """Execute the complete CDSS training and evaluation pipeline."""
    logger.info("=" * 70)
    logger.info("Sepsis Clinical Decision Support System -- Pipeline Start")
    logger.info("=" * 70)

    # 1. Load raw data --------------------------------------------------
    raw_df = load_dataset()

    # 2. Missing value analysis + heatmap --------------------------------
    plot_missing_value_heatmap(raw_df)

    # 3-4. Clean, impute, derive proxy label -----------------------------
    df, report = run_full_preprocessing(raw_df)
    _print_preprocessing_report(report)

    # 5. Encode categorical variables ------------------------------------
    df_encoded, _encoders = encode_categorical_variables(df)

    # 6. Feature selection (Mutual Information) --------------------------
    X_all = df_encoded[config.NUMERIC_FEATURES]
    y = df_encoded[config.TARGET_COLUMN]

    ranking = rank_features_by_mutual_information(X_all, y)
    plot_feature_importance(ranking)
    selected_features = select_top_k_features(ranking, k=config.TOP_K_FEATURES)

    print("\n--- Biomarker Importance Ranking (Mutual Information) ---")
    print(ranking.to_string(index=False))
    print(f"\nSelected top-{config.TOP_K_FEATURES} biomarkers: {selected_features}\n")

    X_selected = df_encoded[selected_features]

    # 7. Stratified 5-fold cross-validation of the TAN classifier -------
    logger.info("Running Stratified %d-Fold Cross-Validation...", config.N_CV_FOLDS)
    cv_result = stratified_cross_validate(X_selected, y)
    summary = cv_result.summary()

    print("\n--- Stratified 5-Fold Cross-Validation Results ---")
    print(summary.to_string(index=False))
    print()

    # 8. Visualisations ---------------------------------------------------
    plot_confusion_matrix(cv_result.out_of_fold_true, cv_result.out_of_fold_pred)
    auc_value = plot_roc_curve(cv_result.out_of_fold_true, cv_result.out_of_fold_proba)
    plot_precision_recall_curve(cv_result.out_of_fold_true, cv_result.out_of_fold_proba)
    print(f"Out-of-fold ROC AUC: {auc_value:.3f}\n")

    # 9. Train final model on the full dataset and persist artifacts ----
    final_df = X_selected.copy()
    final_df[config.TARGET_COLUMN] = y.values
    final_disc, bin_edges = discretize_features(final_df, selected_features)

    final_model = TANModel()
    final_model.fit(final_disc)

    save_artifact(final_model, config.MODEL_ARTIFACT_PATH)
    save_artifact(bin_edges, config.BIN_EDGES_ARTIFACT_PATH)
    save_artifact(selected_features, config.FEATURE_LIST_ARTIFACT_PATH)

    logger.info("Final model and artifacts saved to '%s'.", config.MODEL_DIR)
    print(f"Model artifacts saved to: {config.MODEL_DIR}")
    print(f"Visualisations saved to: {config.OUTPUT_DIR}")
    print("\nPipeline complete. Use predict.py to score new patients.\n")


def _print_preprocessing_report(report) -> None:
    """Pretty-print the preprocessing audit report to stdout.

    Args:
        report: A ``preprocessing.PreprocessingReport`` instance.
    """
    print("\n--- Missing Value Analysis (raw data) ---")
    print(report.missing_value_percent.to_string())

    print("\n--- Invalid Value Counts (out-of-range, treated as missing) ---")
    for col, count in report.invalid_value_counts.items():
        if count:
            print(f"  {col}: {count} invalid value(s)")

    print(f"\nDuplicates removed: {report.duplicates_removed}")
    print(f"Imputation strategy: {report.imputation_strategy}")
    print(
        f"\nDerived proxy sepsis label -> "
        f"Positive: {report.label_positive_count} "
        f"({report.label_positive_rate:.1%}) | "
        f"Negative: {report.label_negative_count} "
        f"({1 - report.label_positive_rate:.1%})\n"
    )


if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as exc:  # pragma: no cover - top-level safety net
        logger.exception("Pipeline failed: %s", exc)
        sys.exit(1)
