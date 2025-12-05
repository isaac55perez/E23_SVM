"""Sklearn SVM wrapper"""
import logging
import numpy as np
from sklearn.svm import SVC
from typing import Tuple
from .base_svm import BaseSVM


logger = logging.getLogger(__name__)


class SklearnSVM(BaseSVM):
    """Wrapper for sklearn SVM with attribute extraction"""

    def __init__(self, kernel='linear', C=1.0):
        self.kernel = kernel
        self.C = C
        self.model = SVC(kernel=kernel, C=C)
        logger.info(f"Initialized SklearnSVM: kernel={kernel}, C={C}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'SklearnSVM':
        """Train the SVM"""
        logger.debug(f"Training on {X.shape[0]} samples")
        self.model.fit(X, y)
        logger.info(f"Training complete: {len(self.model.support_)} support vectors")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        return self.model.predict(X)

    def get_support_vectors(self) -> np.ndarray:
        """Return support vectors"""
        return self.model.support_vectors_

    def get_hyperplane_params(self) -> Tuple[np.ndarray, float]:
        """Return hyperplane parameters (w, b)"""
        return self.model.coef_[0], self.model.intercept_[0]

    def get_margin_width(self) -> float:
        """Return margin width (2/||w||)"""
        w = self.model.coef_[0]
        return 2.0 / np.linalg.norm(w)

    def get_num_support_vectors(self) -> int:
        """Return number of support vectors"""
        return len(self.model.support_)
