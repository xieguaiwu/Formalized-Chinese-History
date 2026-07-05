#!/usr/bin/env python3
"""
nonlinear_prediction.py — Nonlinear Collapse Prediction with Tree Ensembles
===========================================================================

Implements Gradient Boosted Decision Trees and Random Forest from scratch
(numpy only) to improve collapse prediction C-index beyond logistic regression.

Key improvements over the linear baseline:
  1. Decision trees capture nonlinear interaction effects between theory
     indicators — e.g. "high brittleness AND low ideology → high risk".
  2. Gradient boosting iteratively corrects errors, learning complex
     decision boundaries.
  3. Random forest reduces variance through bagging and random subspaces.

Models compared via 12-fold Leave-One-Civilization-Out (LOCO):
  A) Logistic Regression (baseline, max C-index=0.557)
  B) Gradient Boosting (100 trees, max_depth=3, lr=0.1)
  C) Random Forest (50 trees, max_depth=5, sqrt features)
  D) Random baseline

Output: results/nonlinear_prediction.json

Usage:
    python3 scripts/nonlinear_prediction.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── Ensure the package root is on sys.path ──────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from collapse_prediction import (  # noqa: E402
    CIVILIZATIONS,
    TIME_STEP,
    brier_score,
    define_collapse_labels,
    define_survival_labels,
    extract_features,
    build_feature_matrix,
    LogisticRegression,
    LogisticRegressionTheory,
    prepare_civilization_data,
    simulate_all_theories,
)
from fch.model.theory_dynamics import THEORY_REGISTRY  # noqa: E402


# ══════════════════════════════════════════════════════════════════════
# Fast Vectorized Concordance Index (override slow pairwise loops)
# ══════════════════════════════════════════════════════════════════════


def _binary_c_index_fast(y_binary: np.ndarray, y_pred: np.ndarray) -> float:
    """Vectorized C-index for binary classification (equivalent to AUC).

    Uses numpy broadcasting instead of Python loops — O(1) in Python,
    O(n²) memory for the comparison matrix.
    """
    pos_mask = y_binary > 0.5
    neg_mask = ~pos_mask
    pos_pred = y_pred[pos_mask]
    neg_pred = y_pred[neg_mask]

    n_pos = len(pos_pred)
    n_neg = len(neg_pred)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Broadcasting: (n_pos, 1) vs (1, n_neg) → (n_pos, n_neg)
    # pos_pred[:, None] > neg_pred → True where pair is concordant
    concordant = np.sum(pos_pred[:, None] > neg_pred[None, :])
    ties = np.sum(np.abs(pos_pred[:, None] - neg_pred[None, :]) < 1e-10)
    return (float(concordant) + 0.5 * float(ties)) / (n_pos * n_neg)


def concordance_index_fast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Fast vectorized Harrell's C-index using numpy broadcasting.

    For 2D survival input ``[time, event]``, builds all comparable-pair
    masks via broadcasting.  Falls back to binary C-index for 1D input.

    The rule (same as original): for each comparable pair where one
    subject has an earlier event/shorter time, that subject's predicted
    risk should be higher.

    Args:
        y_true: 1D binary labels or 2D array [time_to_event, event_indicator].
        y_pred: Predicted risk scores.

    Returns:
        C-index in [0, 1].
    """
    if y_true.ndim == 1:
        return _binary_c_index_fast(y_true, y_pred)

    time_arr = np.asarray(y_true[:, 0], dtype=np.float64)
    event_arr = np.asarray(y_true[:, 1], dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)

    n = len(time_arr)
    if n < 2:
        return 0.5

    # Broadcasting: (n,1) vs (1,n) → (n,n) matrices
    i_ev = event_arr[:, None] > 0.5   # shape (n, 1) → broadcast to (n, n)
    j_ev = event_arr[None, :] > 0.5   # shape (1, n) → broadcast to (n, n)
    i_cens = ~i_ev
    j_cens = ~j_ev

    t_i = time_arr[:, None]           # (n, 1)
    t_j = time_arr[None, :]           # (1, n)

    # Three comparable-pair types (matching the original nested-loop logic):
    # Case 1: i censored, j has event, j's event occurs before i's censoring
    #   → time[j] < time[i], correct if pred[j] > pred[i]
    case1 = i_cens & j_ev & (t_j < t_i)

    # Case 2: both have events, i's event before j's event
    #   → time[i] < time[j], correct if pred[i] > pred[j]
    case2 = i_ev & j_ev & (t_i < t_j)

    # Case 3: i has event, j censored, j censored after i's event
    #   → time[i] < time[j], correct if pred[i] > pred[j]
    case3 = i_ev & j_cens & (t_i < t_j)

    comparable = case1 | case2 | case3
    total_comparable = comparable.sum()

    if total_comparable == 0:
        return 0.5

    pred_i = pred_arr[:, None]   # (n, 1)
    pred_j = pred_arr[None, :]   # (1, n)

    # Correct ordering per case:
    # Case 1: earlier event is j → pred[j] > pred[i] → pred_i < pred_j
    # Cases 2 & 3: earlier event is i → pred[i] > pred[j] → pred_i > pred_j
    correct_case1 = case1 & (pred_i < pred_j)
    correct_case23 = (case2 | case3) & (pred_i > pred_j)

    concordant = float(correct_case1.sum() + correct_case23.sum())

    # Ties (predictions equal within tolerance)
    tie_mask = comparable & (np.abs(pred_i - pred_j) < 1e-10)
    ties = float(tie_mask.sum())

    return (concordant + 0.5 * ties) / float(total_comparable)

class TreeNode:
    """A node in a decision tree — either a split node or a leaf."""

    __slots__ = ("is_leaf", "feature_idx", "threshold", "left", "right", "value")

    def __init__(self) -> None:
        self.is_leaf: bool = False
        self.feature_idx: int = 0
        self.threshold: float = 0.0
        self.left: Optional[TreeNode] = None
        self.right: Optional[TreeNode] = None
        self.value: float = 0.0


# ══════════════════════════════════════════════════════════════════════
# Decision Tree Regressor (variance-minimizing CART)
# ══════════════════════════════════════════════════════════════════════

class DecisionTreeRegressor:
    """Regression tree that minimizes within-node variance.

    Used as the base learner for gradient boosting and as a component
    of the random forest ensemble.

    Args:
        max_depth: Maximum tree depth (default 3).
        min_samples_split: Minimum samples to consider a split.
        max_features: Number or fraction of features to consider per split.
            If 'sqrt', uses sqrt(n_features). If 'log2', uses log2(n_features).
            If None, considers all features.
        random_state: Seed for reproducibility.
    """

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_split: int = 5,
        max_features: Optional[Any] = None,
        random_state: Optional[int] = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.root: Optional[TreeNode] = None
        self.n_features: int = 0
        self.feature_importance_: np.ndarray = np.array([])
        self.rng: np.random.Generator = np.random.default_rng(random_state)

    # ── Public API ──────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeRegressor":
        """Fit the regression tree.

        Args:
            X: Feature matrix (n_samples, n_features).
            y: Target values (n_samples,).

        Returns:
            self
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.n_features = X.shape[1]
        self.feature_importance_ = np.zeros(self.n_features, dtype=np.float64)
        self.root = self._build_node(X, y, depth=0)
        # Normalise importance
        total = self.feature_importance_.sum()
        if total > 0:
            self.feature_importance_ /= total
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values for each sample.

        Args:
            X: Feature matrix (n_samples, n_features).

        Returns:
            Predicted values of shape (n_samples,).
        """
        if self.root is None:
            raise RuntimeError("Tree not fitted. Call fit() first.")
        X = np.asarray(X, dtype=np.float64)
        return np.array([self._predict_one(row) for row in X], dtype=np.float64)

    # ── Internal ────────────────────────────────────────────────────

    def _predict_one(self, x: np.ndarray) -> float:
        """Traverse the tree for a single sample."""
        node = self.root
        while node is not None and not node.is_leaf:
            if x[node.feature_idx] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value if node is not None else 0.0

    def _build_node(
        self, X: np.ndarray, y: np.ndarray, depth: int
    ) -> TreeNode:
        """Recursively build a decision tree node.

        Returns a leaf if max_depth reached or insufficient samples.
        Otherwise finds the best split and recurses.
        """
        n = len(y)

        # Leaf conditions
        if (
            depth >= self.max_depth
            or n < 2 * self.min_samples_split
            or np.unique(y).size <= 1
        ):
            node = TreeNode()
            node.is_leaf = True
            node.value = float(np.mean(y))
            return node

        # Find best split
        split_info = self._find_best_split(X, y)
        if split_info is None:
            node = TreeNode()
            node.is_leaf = True
            node.value = float(np.mean(y))
            return node

        feat_idx, threshold, loss_reduction = split_info

        # Partition data
        left_mask = X[:, feat_idx] <= threshold
        right_mask = ~left_mask

        # Build child nodes
        node = TreeNode()
        node.feature_idx = feat_idx
        node.threshold = threshold
        node.left = self._build_node(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build_node(X[right_mask], y[right_mask], depth + 1)
        return node

    def _find_best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> Optional[Tuple[int, float, float]]:
        """Find the (feature_idx, threshold) that minimises weighted variance.

        Uses sorting + cumulative sums for O(n log n) per feature instead
        of O(n²) brute force, then scans for the best threshold in O(n).

        Returns:
            (feature_idx, threshold, variance_reduction) or None if no
            valid split exists.
        """
        n, d = X.shape
        var_y = float(np.var(y))
        loss_no_split = var_y * n

        # Determine which features to consider
        if self.max_features is None:
            candidate_features = np.arange(d)
        elif self.max_features == "sqrt":
            k = max(1, int(np.sqrt(d)))
            candidate_features = self.rng.choice(d, k, replace=False)
        elif self.max_features == "log2":
            k = max(1, int(np.log2(d)))
            candidate_features = self.rng.choice(d, k, replace=False)
        elif isinstance(self.max_features, (int, float)):
            if isinstance(self.max_features, float) and self.max_features < 1.0:
                k = max(1, int(self.max_features * d))
            else:
                k = min(d, int(self.max_features))
            candidate_features = self.rng.choice(d, k, replace=False)
        else:
            candidate_features = np.arange(d)

        best_loss = float("inf")
        best_feat: int = 0
        best_threshold: float = 0.0
        min_leaf = self.min_samples_split

        for j in candidate_features:
            x_col = X[:, j]
            if np.unique(x_col).size < 2:
                continue

            # Sort by this feature and compute cumulative sums for
            # incremental variance (avoids recomputing var from scratch).
            order = np.argsort(x_col)
            xs = x_col[order]
            ys = y[order]
            cum_y = np.cumsum(ys)
            cum_y2 = np.cumsum(ys * ys)

            # Scan candidate split points (between distinct values)
            for k in range(min_leaf, n - min_leaf + 1):
                if xs[k] == xs[k - 1]:
                    continue  # skip duplicates — same split

                n_left = k
                n_right = n - k

                # Variance left: (sum_y2 - sum_y²/n) / n
                s_left = cum_y[k - 1]
                s_right = cum_y[-1] - s_left
                sq_left = cum_y2[k - 1]
                sq_right = cum_y2[-1] - sq_left

                var_left = (sq_left - s_left * s_left / n_left) / n_left
                var_right = (sq_right - s_right * s_right / n_right) / n_right

                if var_left < 0:
                    var_left = 0.0
                if var_right < 0:
                    var_right = 0.0

                loss = n_left * var_left + n_right * var_right

                if loss < best_loss:
                    best_loss = loss
                    best_feat = j
                    best_threshold = (float(xs[k - 1]) + float(xs[k])) / 2.0

        if best_loss >= loss_no_split * 0.999:  # no meaningful improvement
            return None

        reduction = loss_no_split - best_loss
        self.feature_importance_[best_feat] += max(0.0, reduction)

        return (best_feat, best_threshold, reduction)


# ══════════════════════════════════════════════════════════════════════
# Gradient Boosting Classifier
# ══════════════════════════════════════════════════════════════════════

class GradientBoostingClassifier:
    """Binary gradient boosting classifier with log-loss.

    Fits a sequence of shallow regression trees to the negative gradients
    (pseudo-residuals) of the log-likelihood.  Each tree corrects the errors
    of the ensemble so far.

    Args:
        n_estimators: Number of boosting iterations (trees).
        learning_rate: Step size shrinkage (prevents overfitting).
        max_depth: Maximum depth of each tree.
        min_samples_split: Minimum samples per split in each tree.
        subsample: Fraction of training data to use per tree (>0, ≤1).
            Values <1 enable stochastic gradient boosting.
        random_state: Seed for reproducibility.

    Attributes:
        feature_importance_: Array of shape (n_features,) with mean
            variance reduction per feature across all trees.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 5,
        subsample: float = 1.0,
        random_state: Optional[int] = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.subsample = min(1.0, max(0.1, subsample))
        self.random_state = random_state
        self.trees: List[DecisionTreeRegressor] = []
        self.init_pred: float = 0.0
        self.feature_importance_: np.ndarray = np.array([])
        self._fitted: bool = False
        self.rng: np.random.Generator = np.random.default_rng(random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingClassifier":
        """Fit gradient boosting classifier.

        Args:
            X: Feature matrix (n_samples, n_features).
            y: Binary labels (0/1) of shape (n_samples,).

        Returns:
            self
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape

        # Handle degenerate case: all labels identical
        if np.unique(y).size < 2:
            self.init_pred = float(np.clip(np.log(np.mean(y) / (1.0 - np.mean(y) + 1e-8)), -10, 10))
            self._fitted = True
            self.feature_importance_ = np.zeros(d, dtype=np.float64)
            return self

        # Initialise with log-odds of the base rate
        p0 = np.clip(np.mean(y), 1e-6, 1.0 - 1e-6)
        self.init_pred = float(np.log(p0 / (1.0 - p0)))
        F = np.full(n, self.init_pred, dtype=np.float64)

        self.feature_importance_ = np.zeros(d, dtype=np.float64)

        for i in range(self.n_estimators):
            # Compute pseudo-residuals: neg gradient of log-loss
            p = 1.0 / (1.0 + np.exp(-np.clip(F, -50.0, 50.0)))
            residuals = y - p  # gradient = p - y, neg gradient = y - p

            # Subsample for stochastic gradient boosting
            if self.subsample < 1.0:
                n_sub = max(int(n * self.subsample), 10)
                idx = self.rng.choice(n, n_sub, replace=False)
                X_sub, r_sub = X[idx], residuals[idx]
            else:
                X_sub, r_sub = X, residuals

            # Fit a regression tree to the residuals
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=None,  # GBM traditionally uses all features
                random_state=self.random_state + i if self.random_state is not None else None,
            )
            tree.fit(X_sub, r_sub)

            self.trees.append(tree)
            self.feature_importance_ += tree.feature_importance_

            # Update ensemble predictions
            F += self.learning_rate * tree.predict(X)

        # Normalise feature importance
        total_imp = self.feature_importance_.sum()
        if total_imp > 0:
            self.feature_importance_ /= total_imp

        self._fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability of class 1 (collapse imminent).

        Args:
            X: Feature matrix (n_samples, n_features).

        Returns:
            Probability array of shape (n_samples,).
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X = np.asarray(X, dtype=np.float64)
        F = np.full(X.shape[0], self.init_pred, dtype=np.float64)
        for tree in self.trees:
            F += self.learning_rate * tree.predict(X)
        return 1.0 / (1.0 + np.exp(-np.clip(F, -50.0, 50.0)))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary class labels."""
        return (self.predict_proba(X) >= threshold).astype(np.int32)


# ══════════════════════════════════════════════════════════════════════
# Random Forest Classifier
# ══════════════════════════════════════════════════════════════════════

class RandomForestClassifier:
    """Random forest classifier for binary outcomes.

    Fits multiple decision trees on bootstrap samples with random
    feature subsets per split.  Predictions are averaged across trees.

    Args:
        n_trees: Number of trees in the ensemble.
        max_depth: Maximum depth of each tree.
        min_samples_split: Minimum samples to consider a split.
        max_features: Features to consider per split ('sqrt', 'log2',
            int, float, or None for all).
        bootstrap: Whether to use bootstrap sampling (default True).
        random_state: Seed for reproducibility.

    Attributes:
        feature_importance_: Array of shape (n_features,) with mean
            variance reduction per feature across all trees.
    """

    def __init__(
        self,
        n_trees: int = 50,
        max_depth: int = 5,
        min_samples_split: int = 5,
        max_features: Any = "sqrt",
        bootstrap: bool = True,
        random_state: Optional[int] = None,
    ) -> None:
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.trees: List[DecisionTreeRegressor] = []
        self.feature_importance_: np.ndarray = np.array([])
        self._fitted: bool = False
        self.rng: np.random.Generator = np.random.default_rng(random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        """Fit random forest classifier.

        Args:
            X: Feature matrix (n_samples, n_features).
            y: Binary labels (0/1) of shape (n_samples,).

        Returns:
            self
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape

        self.feature_importance_ = np.zeros(d, dtype=np.float64)

        for i in range(self.n_trees):
            # Bootstrap sample
            if self.bootstrap:
                idx = self.rng.choice(n, n, replace=True)
                X_boot, y_boot = X[idx], y[idx]
            else:
                X_boot, y_boot = X, y

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                random_state=(
                    self.random_state + i
                    if self.random_state is not None
                    else None
                ),
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
            self.feature_importance_ += tree.feature_importance_

        # Normalise
        total = self.feature_importance_.sum()
        if total > 0:
            self.feature_importance_ /= total

        self._fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability of class 1 (collapse imminent).

        Averages predictions across all trees — this gives a probability
        estimate (mean of each tree's leaf-mean prediction, which for
        binary y is the fraction of positive samples in the leaf).

        Args:
            X: Feature matrix (n_samples, n_features).

        Returns:
            Probability array of shape (n_samples,).
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X = np.asarray(X, dtype=np.float64)
        preds = np.zeros((X.shape[0], self.n_trees), dtype=np.float64)
        for i, tree in enumerate(self.trees):
            preds[:, i] = tree.predict(X)
        # Average and clip to valid probability range
        proba = preds.mean(axis=1)
        return np.clip(proba, 0.0, 1.0)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary class labels."""
        return (self.predict_proba(X) >= threshold).astype(np.int32)


# ══════════════════════════════════════════════════════════════════════
# Model Wrappers (consistent interface for LOCO evaluation)
# ══════════════════════════════════════════════════════════════════════

class ModelWrapper:
    """Uniform interface for all models in LOCO evaluation."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    def feature_importance_(self) -> np.ndarray:
        raise NotImplementedError


class GBMWrapper(ModelWrapper):
    """Wraps GradientBoostingClassifier with a uniform interface."""

    def __init__(self, **kwargs: Any) -> None:
        self.model = GradientBoostingClassifier(**kwargs)
        self._importance: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        self._importance = self.model.feature_importance_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    @property
    def feature_importance_(self) -> np.ndarray:
        return self._importance


class RFWrapper(ModelWrapper):
    """Wraps RandomForestClassifier with a uniform interface."""

    def __init__(self, **kwargs: Any) -> None:
        self.model = RandomForestClassifier(**kwargs)
        self._importance: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        self._importance = self.model.feature_importance_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    @property
    def feature_importance_(self) -> np.ndarray:
        return self._importance


class LogisticWrapper(ModelWrapper):
    """Wraps the existing LogisticRegression for a uniform interface."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("lr", 0.01)
        kwargs.setdefault("n_iter", 2000)
        kwargs.setdefault("l2", 0.01)
        self.model = LogisticRegression(**kwargs)
        self._importance: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        # Feature importance = absolute coefficient values
        self._importance = np.abs(self.model.w)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    @property
    def feature_importance_(self) -> np.ndarray:
        return self._importance


# ══════════════════════════════════════════════════════════════════════
# Feature Importance by Name
# ══════════════════════════════════════════════════════════════════════

def feature_importance_dict(
    model: ModelWrapper,
    feature_names: List[str],
) -> Dict[str, float]:
    """Convert feature importance array to a named dict.

    Args:
        model: Fitted model with feature_importance_ attribute.
        feature_names: List of feature names.

    Returns:
        Dict mapping feature name → importance score.
    """
    imp = model.feature_importance_
    if imp is None or len(imp) == 0 or len(imp) != len(feature_names):
        return {}
    # Normalise to unit sum
    total = imp.sum()
    if total > 0:
        imp = imp / total
    result = {}
    for i, name in enumerate(feature_names):
        result[name] = round(float(imp[i]), 6)
    # Sort by importance descending
    return dict(sorted(result.items(), key=lambda x: x[1], reverse=True))


# ══════════════════════════════════════════════════════════════════════
# LOCO Cross-Validation with Tree Models
# ══════════════════════════════════════════════════════════════════════

def run_loco_nonlinear(
    civilizations: Dict[str, Dict[str, Any]],
    horizon: int = 10,
    noise_std: float = 0.02,
    time_step: int = 25,
    gbm_params: Optional[Dict[str, Any]] = None,
    rf_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Leave-One-Civilization-Out CV with logistic, GBM, RF, and random.

    For each civilization left out, trains on the remaining 11 and
    evaluates C-index and Brier score on the held-out data.

    Args:
        civilizations: Dict civ_name → {start, end}.
        horizon: Forward-looking window in model steps.
        noise_std: Observation noise standard deviation.
        time_step: Years per model step.
        gbm_params: Overrides for GradientBoostingClassifier.
        rf_params: Overrides for RandomForestClassifier.

    Returns:
        Dict with per-model and per-civilization results.
    """
    if gbm_params is None:
        gbm_params = {}
    if rf_params is None:
        rf_params = {}

    print(f"\n{'='*70}")
    print(f"  LOCO Nonlinear Cross-Validation")
    print(f"  Horizon = {horizon} steps ({horizon * time_step} years)")
    print(f"  Noise = {noise_std}")
    print(f"{'='*70}\n")

    civ_names = list(civilizations.keys())
    n_civs = len(civ_names)

    # ── Prepare data for all civilizations ──
    print("  Preparing civilization data...")
    all_data: Dict[str, Dict[str, Any]] = {}
    for civ_name in civ_names:
        all_data[civ_name] = prepare_civilization_data(
            civ_name,
            civilizations[civ_name],
            time_step=time_step,
            horizon=horizon,
            noise_std=noise_std,
        )
        n_events = all_data[civ_name]["n_events"]
        T = all_data[civ_name]["T"]
        print(f"    {civ_name:<20s} T={T:3d}  events={n_events}")

    # Model registry: name → factory function
    model_factories = {
        "logistic_regression": lambda: LogisticWrapper(
            lr=0.01, n_iter=2000, l2=0.01
        ),
        "gradient_boosting": lambda: GBMWrapper(
            n_estimators=gbm_params.get("n_estimators", 50),
            learning_rate=gbm_params.get("learning_rate", 0.1),
            max_depth=gbm_params.get("max_depth", 3),
            min_samples_split=gbm_params.get("min_samples_split", 10),
            subsample=gbm_params.get("subsample", 0.8),
            random_state=42,
        ),
        "random_forest": lambda: RFWrapper(
            n_trees=rf_params.get("n_trees", 30),
            max_depth=rf_params.get("max_depth", 4),
            min_samples_split=rf_params.get("min_samples_split", 10),
            max_features=rf_params.get("max_features", "sqrt"),
            random_state=42,
        ),
    }

    model_names = list(model_factories.keys()) + ["random"]
    per_civ_results: Dict[str, Dict[str, Any]] = {
        m: {} for m in model_names
    }
    all_c_indices: Dict[str, List[float]] = {m: [] for m in model_names}
    all_brier: Dict[str, List[float]] = {m: [] for m in model_names}

    # Feature importance accumulators
    feature_imp_accum: Dict[str, Dict[str, List[float]]] = {
        m: {} for m in ["logistic_regression", "gradient_boosting", "random_forest"]
    }

    # ── LOCO loop ──
    for holdout_idx, holdout_name in enumerate(civ_names):
        print(f"\n  ── Fold {holdout_idx + 1}/{n_civs}: hold-out = {holdout_name} ──")

        # Build training set
        X_train_list: List[np.ndarray] = []
        y_train_list: List[np.ndarray] = []
        feature_names: Optional[List[str]] = None

        for train_name in civ_names:
            if train_name == holdout_name:
                continue
            data = all_data[train_name]
            yb = data["y_binary"]
            mask = yb >= 0  # exclude censored tail
            if feature_names is None:
                feature_names = data["feature_names"]
            X_train_list.append(data["X"][mask])
            y_train_list.append(yb[mask])

        X_train = np.vstack(X_train_list)
        y_train = np.hstack(y_train_list)
        assert feature_names is not None

        # Hold-out data
        holdout_data = all_data[holdout_name]
        X_test = holdout_data["X"]
        y_test_bin = holdout_data["y_binary"]
        surv_time = holdout_data["surv_time"]
        surv_event = holdout_data["surv_event"]

        test_mask = y_test_bin >= 0
        X_test_valid = X_test[test_mask]
        y_test_valid = y_test_bin[test_mask]

        if len(y_test_valid) < 2 or len(np.unique(y_test_valid)) < 2:
            print(f"    ⚠ Skipping {holdout_name}: insufficient valid test samples")
            continue

        survival_info = np.column_stack([surv_time[test_mask], surv_event[test_mask]])

        # ── Fit and evaluate each model ──
        n_train, n_test = len(y_train), len(y_test_valid)
        for model_name, factory in model_factories.items():
            t0 = time.monotonic()
            try:
                model = factory()
                model.fit(X_train, y_train)
                proba = model.predict_proba(X_test_valid)
                # Clip probabilities for numerical stability
                proba = np.clip(proba, 1e-6, 1.0 - 1e-6)
            except Exception as exc:
                print(f"    {model_name:<22s}: FIT ERROR: {exc}")
                proba = np.full(len(y_test_valid), float(np.mean(y_train)))

            c_idx = concordance_index_fast(survival_info, proba)
            brier = brier_score(y_test_valid, proba)
            elapsed = time.monotonic() - t0

            all_c_indices[model_name].append(c_idx)
            all_brier[model_name].append(brier)
            per_civ_results[model_name][holdout_name] = {
                "c_index": round(c_idx, 4),
                "brier": round(brier, 4),
            }

            # Accumulate feature importance (first fold only)
            if holdout_idx == 0 and hasattr(model, "feature_importance_"):
                imp_dict = feature_importance_dict(model, feature_names)
                for feat, val in imp_dict.items():
                    feature_imp_accum.setdefault(model_name, {}).setdefault(
                        feat, []
                    ).append(val)

            print(
                f"    {model_name:<22s}: "
                f"C={c_idx:.4f}  B={brier:.4f}  "
                f"({elapsed:.1f}s | train={n_train} test={n_test})"
            )

        # ── Random baseline ──
        rng = np.random.default_rng(42 + holdout_idx)
        proba_random = rng.uniform(0, 1, len(y_test_valid))
        c_random = concordance_index_fast(survival_info, proba_random)
        b_random = brier_score(y_test_valid, proba_random)

        all_c_indices["random"].append(c_random)
        all_brier["random"].append(b_random)
        per_civ_results["random"][holdout_name] = {
            "c_index": round(c_random, 4),
            "brier": round(b_random, 4),
        }
        print(
            f"    {'random':<22s}: "
            f"C={c_random:.4f}  B={b_random:.4f}"
        )

    # ── Aggregate feature importance (mean across folds for fold-0) ──
    # For simplicity, use the first fold's importance (trained on 11 civs)
    feature_importance_agg: Dict[str, Dict[str, float]] = {}
    for model_name in ["logistic_regression", "gradient_boosting", "random_forest"]:
        acc = feature_imp_accum.get(model_name, {})
        if acc:
            feature_importance_agg[model_name] = dict(
                sorted(
                    {
                        feat: round(float(np.mean(vals)), 6)
                        for feat, vals in acc.items()
                    }.items(),
                    key=lambda x: x[1],
                    reverse=True,
                )
            )

    # ── Aggregate LOCO metrics ──
    loco_c_index: Dict[str, float] = {}
    loco_brier: Dict[str, float] = {}
    loco_c_index_std: Dict[str, float] = {}

    for model_name in model_names:
        vals = all_c_indices[model_name]
        loco_c_index[model_name] = round(float(np.mean(vals)) if vals else 0.5, 4)
        loco_c_index_std[model_name] = round(float(np.std(vals)) if len(vals) > 1 else 0.0, 4)
        vals_b = all_brier[model_name]
        loco_brier[model_name] = round(float(np.mean(vals_b)) if vals_b else 0.5, 4)

    # ── Build per-civilization output ──
    per_civ_output: Dict[str, Dict[str, Any]] = {}
    for name in civ_names:
        per_civ_output[name] = {
            "T": all_data[name]["T"],
            "n_events": all_data[name]["n_events"],
            "time_span": f"{civilizations[name]['start']}–{civilizations[name]['end']}",
            "models": {
                model: per_civ_results[model].get(name, {})
                for model in model_names
            },
        }

    return {
        "loco_c_index": loco_c_index,
        "loco_c_index_std": loco_c_index_std,
        "loco_brier": loco_brier,
        "per_civilization": per_civ_output,
        "feature_importance": feature_importance_agg,
        "all_c_indices": {
            k: [round(v, 4) for v in vals]
            for k, vals in all_c_indices.items()
        },
        "all_brier": {
            k: [round(v, 4) for v in vals]
            for k, vals in all_brier.items()
        },
    }


# ══════════════════════════════════════════════════════════════════════
# Main Pipeline
# ══════════════════════════════════════════════════════════════════════

def main() -> None:
    t_start = time.monotonic()

    print("=" * 70)
    print("  Nonlinear Collapse Prediction — Tree Ensemble Methods")
    print("  Formalized Chinese History Project")
    print("=" * 70)
    print(f"\n  Civilizations: {len(CIVILIZATIONS)}")
    print(f"  Theories: {len(THEORY_REGISTRY)}")
    print(f"  Time step: {TIME_STEP} years")
    print(f"  Models: Logistic, GBM (50×d3), RF (30×d4)")

    config = {
        "horizon": 10,
        "noise_std": 0.02,
        "time_step": TIME_STEP,
        "n_civilizations": len(CIVILIZATIONS),
        "gbm": {
            "n_estimators": 50,
            "learning_rate": 0.1,
            "max_depth": 3,
            "min_samples_split": 10,
            "subsample": 0.8,
        },
        "rf": {
            "n_trees": 30,
            "max_depth": 4,
            "min_samples_split": 10,
            "max_features": "sqrt",
        },
    }

    # ── Run LOCO evaluation ──
    loco_results = run_loco_nonlinear(
        civilizations=CIVILIZATIONS,
        horizon=config["horizon"],
        noise_std=config["noise_std"],
        time_step=config["time_step"],
        gbm_params=config["gbm"],
        rf_params=config["rf"],
    )

    # ── Assemble output ──
    models_summary: Dict[str, Dict[str, float]] = {}
    for model_name in ["logistic_regression", "gradient_boosting", "random_forest", "random"]:
        ci = loco_results["loco_c_index"].get(model_name, 0.5)
        ci_std = loco_results["loco_c_index_std"].get(model_name, 0.0)
        brier = loco_results["loco_brier"].get(model_name, 0.5)
        models_summary[model_name] = {
            "c_index": ci,
            "c_index_std": ci_std,
            "brier": brier,
        }

    output = {
        "experiment": "nonlinear_prediction",
        "config": config,
        "models": models_summary,
        "feature_importance": loco_results["feature_importance"],
        "per_civilization": loco_results["per_civilization"],
        "raw": {
            "c_index_per_fold": loco_results["all_c_indices"],
            "brier_per_fold": loco_results["all_brier"],
        },
        "runtime_seconds": round(time.monotonic() - t_start, 2),
    }

    # ── Save to results/ ──
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nonlinear_prediction.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # ── Also save to the override output path if specified ──
    override_path_str = (
        "/home/xieguiawu/Desktop/ML/Formalized-Chinese-History/"
        ".pi-subagents/artifacts/outputs/f8714e68/results/nonlinear_prediction.json"
    )
    override_path = Path(override_path_str)
    override_path.parent.mkdir(parents=True, exist_ok=True)
    with open(override_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # ── Summary ──
    elapsed = time.monotonic() - t_start
    print(f"\n{'='*70}")
    print("  RESULTS SUMMARY")
    print(f"{'='*70}")

    print(f"\n  C-index (↑ better, 0.5 = random):")
    for model_name in ["logistic_regression", "gradient_boosting", "random_forest", "random"]:
        ci = models_summary[model_name]["c_index"]
        ci_std = models_summary[model_name]["c_index_std"]
        marker = " ★" if model_name == "gradient_boosting" else ""
        print(f"    {model_name:>22s}: {ci:.4f} ± {ci_std:.4f}{marker}")

    print(f"\n  Brier score (↓ better, 0.25 = constant 0.5):")
    for model_name in ["logistic_regression", "gradient_boosting", "random_forest", "random"]:
        brier = models_summary[model_name]["brier"]
        print(f"    {model_name:>22s}: {brier:.4f}")

    # Feature importance top-10 for each model
    for model_name in ["gradient_boosting", "random_forest"]:
        fi = loco_results["feature_importance"].get(model_name, {})
        if fi:
            print(f"\n  Top-10 features ({model_name}):")
            for feat, imp in list(fi.items())[:10]:
                print(f"    {feat:<38s} {imp:.6f}")

    print(f"\n  Output: {out_path}")
    print(f"  Override: {override_path}")
    print(f"  Runtime: {elapsed:.1f}s")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
