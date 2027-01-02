"""Binary moderation using one joint safe and abuse-subtype classifier."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted


class SubtypeDetector(ClassifierMixin, BaseEstimator):
    """Learn one class per subtype and collapse all non-safe scores at inference.

    Subtypes are training targets only. The server needs just the normal
    feature matrix. category_model.pkl still provides user-facing labels.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, *, subtypes, sample_weight=None):
        y = np.asarray(y)
        tags = np.asarray(subtypes, dtype=str)
        if tags.shape != y.shape or not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Expected one subtype per row and binary labels 0 and 1")
        # Keep the safe class reserved even for custom files with missing or
        # inconsistent subtype annotations on aggressive rows.
        tags = np.where((tags == "safe") | (tags == ""), "general", tags)
        targets = np.where(y == 0, "safe", tags)
        self.estimator_ = clone(self.estimator).fit(X, targets, sample_weight=sample_weight)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = self.estimator_.n_features_in_
        self.safe_index_ = list(self.estimator_.classes_).index("safe")
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "safe_index_")
        safe = self.estimator_.predict_proba(X)[:, self.safe_index_]
        return np.column_stack((safe, 1.0 - safe))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
