"""
feature_selection.py
=====================
Automatic biomarker importance ranking.

Method choice: Mutual Information
----------------------------------
Mutual Information (MI) is used rather than Elastic Net or Recursive
Feature Elimination for two reasons specific to this project:

1. **Statistical fit**: MI makes no linearity assumption (unlike Elastic
   Net's underlying logistic/linear model) and captures non-linear
   dependencies between vitals and sepsis risk, which is important given
   how threshold-like clinical deterioration signals tend to be.
2. **Methodological consistency with the model**: the Tree-Augmented
   Naive Bayes (TAN) classifier itself is built by computing pairwise
   mutual information between features (conditioned on the class) to
   construct its maximum-spanning tree (see ``tan_model.py``). Using MI
   for feature selection keeps the same statistical quantity driving both
   feature ranking and structure learning, giving a coherent, explainable
   pipeline end-to-end -- exactly the kind of transparency a clinical
   decision support system needs.
"""

from __future__ import annotations

import pandas as pd
from sklearn.feature_selection import mutual_info_classif

import config
from utils import get_logger

logger = get_logger(__name__)


def rank_features_by_mutual_information(
    X: pd.DataFrame, y: pd.Series, random_state: int = config.RANDOM_STATE
) -> pd.DataFrame:
    """Rank candidate biomarkers by mutual information with the target.

    Args:
        X: Feature matrix (continuous biomarkers, pre-discretisation).
        y: Binary target vector (proxy sepsis label).
        random_state: Seed for MI's internal noise-based tie breaking.

    Returns:
        A DataFrame with columns ``['feature', 'mutual_information']``,
        sorted in descending order of importance.

    Raises:
        ValueError: If ``X`` and ``y`` have mismatched lengths.
    """
    if len(X) != len(y):
        raise ValueError(
            f"X has {len(X)} rows but y has {len(y)} rows; they must match."
        )

    mi_scores = mutual_info_classif(
        X, y, discrete_features=False, random_state=random_state
    )
    ranking = (
        pd.DataFrame({"feature": X.columns, "mutual_information": mi_scores})
        .sort_values("mutual_information", ascending=False)
        .reset_index(drop=True)
    )
    logger.info("Mutual information ranking:\n%s", ranking.to_string(index=False))
    return ranking


def select_top_k_features(
    ranking: pd.DataFrame, k: int = config.TOP_K_FEATURES
) -> list[str]:
    """Select the top-``k`` features from a ranking DataFrame.

    Args:
        ranking: Output of :func:`rank_features_by_mutual_information`.
        k: Number of top features to keep. Values larger than the number
            of available features are clipped automatically.

    Returns:
        List of selected feature names, in descending order of importance.
    """
    k = min(k, len(ranking))
    selected = ranking.head(k)["feature"].tolist()
    logger.info("Selected top-%d feature(s): %s", k, selected)
    return selected
