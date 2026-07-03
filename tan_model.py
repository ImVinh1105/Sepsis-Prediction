"""
tan_model.py
============
Tree-Augmented Naive Bayes (TAN) classifier, implemented with ``pgmpy``,
following the structure-learning + parameter-learning methodology
described in the reference paper:

    1. Compute pairwise (class-conditional) mutual information between
       every pair of feature nodes.
    2. Build the maximum-weight spanning tree over the features using
       those MI weights (Chow-Liu style tree construction).
    3. Augment the tree into a TAN structure by adding a directed edge
       from the class node to every feature node (the "naive" part),
       on top of the spanning tree (the "tree-augmented" part).
    4. Learn the Bayesian parameters (conditional probability tables)
       for the resulting DAG using a Bayesian estimator with a BDeu
       prior (avoids zero-probability CPD entries on this modestly
       sized dataset).
    5. Expose inference (posterior P(class | evidence)) via variable
       elimination.

``pgmpy``'s ``TreeSearch`` estimator implements steps 1-3 directly
(``estimator_type="tan"``), so it is used as the preferred path. A
manual Chow-Liu fallback (steps 1-2 done by hand with
``sklearn.feature_selection.mutual_info_classif`` /
``networkx.maximum_spanning_tree``) is provided in case ``pgmpy``'s
API changes or TAN construction fails for a given input, per the
project's robustness requirement.
"""

from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
import pandas as pd
from pgmpy.estimators import TreeSearch
from pgmpy.inference import VariableElimination
from sklearn.metrics import mutual_info_score

try:
    # pgmpy >= 1.1 renamed BayesianNetwork -> DiscreteBayesianNetwork and
    # moved parameter estimators into pgmpy.parameter_estimator.
    from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
    from pgmpy.parameter_estimator import DiscreteBayesianEstimator as _ParamEstimator
    _NEW_PGMPY_API = True
except ImportError:  # pragma: no cover - older pgmpy (<1.1) versions
    from pgmpy.models import BayesianNetwork
    from pgmpy.estimators import BayesianEstimator as _ParamEstimator
    _NEW_PGMPY_API = False

import config
from utils import get_logger

logger = get_logger(__name__)


class TANModel:
    """Tree-Augmented Naive Bayes classifier wrapping a ``pgmpy``
    :class:`~pgmpy.models.BayesianNetwork`.

    All feature columns passed to :meth:`fit` / :meth:`predict_proba`
    must already be discretised (categorical/string dtype), since
    standard Bayesian Networks model discrete conditional probability
    tables.

    Attributes:
        class_column: Name of the target column.
        model: The fitted ``pgmpy`` BayesianNetwork (``None`` before fit).
        inference: A ``VariableElimination`` engine built on ``model``.
        feature_columns: Feature column names seen during fit.
    """

    def __init__(self, class_column: str = config.TARGET_COLUMN) -> None:
        self.class_column = class_column
        self.model: BayesianNetwork | None = None
        self.inference: VariableElimination | None = None
        self.feature_columns: list[str] = []

    def fit(self, data: pd.DataFrame) -> "TANModel":
        """Learn the TAN structure and its Bayesian parameters.

        Args:
            data: DataFrame containing discretised feature columns plus
                the class column (``self.class_column``). All columns
                must be categorical/string typed.

        Returns:
            ``self``, for chaining.

        Raises:
            ValueError: If ``self.class_column`` is not in ``data``.
        """
        if self.class_column not in data.columns:
            raise ValueError(
                f"Class column '{self.class_column}' not found in training data."
            )

        data = data.astype(str)
        self.feature_columns = [c for c in data.columns if c != self.class_column]

        try:
            dag = self._build_tan_structure_pgmpy(data)
        except Exception as exc:
            logger.warning(
                "pgmpy TreeSearch TAN construction failed (%s); "
                "falling back to manual Chow-Liu TAN construction.", exc,
            )
            dag = self._build_tan_structure_manual(data)

        self.model = BayesianNetwork(dag.edges())
        self.model.add_nodes_from(dag.nodes())

        if _NEW_PGMPY_API:
            # pgmpy >= 1.1: parameter estimator is instantiated first,
            # then passed into model.fit(data, estimator=<instance>).
            estimator = _ParamEstimator(
                prior_type=config.BAYESIAN_ESTIMATOR_PRIOR,
                equivalent_sample_size=config.BDEU_EQUIVALENT_SAMPLE_SIZE,
            )
            self.model.fit(data, estimator=estimator)
        else:  # pragma: no cover - legacy pgmpy (<1.1) API
            self.model.fit(
                data,
                estimator=_ParamEstimator,
                prior_type=config.BAYESIAN_ESTIMATOR_PRIOR,
                equivalent_sample_size=config.BDEU_EQUIVALENT_SAMPLE_SIZE,
            )
        self.inference = VariableElimination(self.model)

        logger.info(
            "TAN model fitted. Nodes=%d, Edges=%d -> %s",
            self.model.number_of_nodes(), self.model.number_of_edges(),
            list(self.model.edges()),
        )
        return self

    def _build_tan_structure_pgmpy(self, data: pd.DataFrame) -> nx.DiGraph:
        """Build the TAN DAG using pgmpy's ``TreeSearch`` estimator.

        Args:
            data: Discretised training data (feature + class columns).

        Returns:
            A directed acyclic graph representing the TAN structure.
        """
        tree_search = TreeSearch(data, root_node=self.feature_columns[0])
        dag = tree_search.estimate(
            estimator_type="tan", class_node=self.class_column, show_progress=False
        )
        return dag

    def _build_tan_structure_manual(self, data: pd.DataFrame) -> nx.DiGraph:
        """Manual Chow-Liu + TAN augmentation fallback.

        Steps:
            1. Compute pairwise mutual information between every pair of
               feature columns.
            2. Build the maximum-weight spanning tree over the features
               using those weights (Chow-Liu tree).
            3. Orient the tree edges away from an arbitrary root (the
               first feature) to obtain a DAG.
            4. Add a directed edge from the class node to every feature
               node (the naive-Bayes augmentation).

        Args:
            data: Discretised training data (feature + class columns).

        Returns:
            A directed acyclic graph representing the TAN structure.
        """
        # Step 1: pairwise mutual information between features.
        graph = nx.Graph()
        graph.add_nodes_from(self.feature_columns)
        for col_a, col_b in itertools.combinations(self.feature_columns, 2):
            mi = mutual_info_score(data[col_a], data[col_b])
            graph.add_edge(col_a, col_b, weight=mi)

        # Step 2: maximum-weight spanning tree (Chow-Liu tree).
        mst = nx.maximum_spanning_tree(graph, weight="weight")

        # Step 3: orient tree edges away from an arbitrary root -> DAG.
        root = self.feature_columns[0]
        dag = nx.DiGraph()
        dag.add_nodes_from(self.feature_columns + [self.class_column])
        for parent, child in nx.bfs_edges(mst, source=root):
            dag.add_edge(parent, child)

        # Step 4: naive-Bayes augmentation -- class points to every feature.
        for feature in self.feature_columns:
            dag.add_edge(self.class_column, feature)

        return dag

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        """Compute posterior class probabilities for each row.

        Args:
            data: DataFrame of discretised feature columns (class column
                may be absent or present -- it is ignored if present).

        Returns:
            An ``(n_samples, 2)`` array of ``[P(class=0), P(class=1)]``.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self.model is None or self.inference is None:
            raise RuntimeError("TANModel must be fitted before calling predict_proba.")

        data = data.astype(str)
        probabilities = np.zeros((len(data), 2))
        state_names = self.model.get_cpds(self.class_column).state_names[
            self.class_column
        ]

        for i, (_, row) in enumerate(data.iterrows()):
            evidence = {
                col: row[col] for col in self.feature_columns if col in data.columns
            }
            evidence = self._sanitize_evidence(evidence)
            try:
                query_result = self.inference.query(
                    variables=[self.class_column],
                    evidence=evidence,
                    show_progress=False,
                )
                values = query_result.values
                for state_idx, state_value in enumerate(state_names):
                    probabilities[i, int(state_value)] = values[state_idx]
            except Exception as exc:
                logger.warning(
                    "Inference failed for row %d (%s); falling back to "
                    "class prior.", i, exc,
                )
                probabilities[i] = self._class_prior()

        # Normalise defensively in case of numerical drift.
        row_sums = probabilities.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return probabilities / row_sums

    def _sanitize_evidence(self, evidence: dict[str, str]) -> dict[str, str]:
        """Drop evidence values that were never observed during training
        for that node, to avoid pgmpy raising on unseen states.

        Args:
            evidence: Raw evidence dict of ``{feature: value}``.

        Returns:
            A filtered evidence dict containing only known states.
        """
        clean: dict[str, str] = {}
        for feature, value in evidence.items():
            cpd = self.model.get_cpds(feature)
            known_states = cpd.state_names[feature]
            if value in known_states:
                clean[feature] = value
            else:
                logger.debug(
                    "Unseen state '%s' for feature '%s' dropped from evidence.",
                    value, feature,
                )
        return clean

    def _class_prior(self) -> np.ndarray:
        """Return the marginal class distribution as a fallback prediction.

        Returns:
            A length-2 array ``[P(class=0), P(class=1)]``.
        """
        cpd = self.model.get_cpds(self.class_column)
        return np.asarray(cpd.values, dtype=float)

    def predict(self, data: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict binary class labels.

        Args:
            data: DataFrame of discretised feature columns.
            threshold: Decision threshold on ``P(class=1)``.

        Returns:
            An array of predicted labels (0 or 1).
        """
        proba = self.predict_proba(data)
        return (proba[:, 1] >= threshold).astype(int)
