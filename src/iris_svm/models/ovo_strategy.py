"""One-vs-One multiclass SVM strategy"""
import logging
import numpy as np
from itertools import combinations
from typing import Dict, Tuple, List
from .base_svm import BaseSVM


logger = logging.getLogger(__name__)


class OvOMulticlassSVM:
    """One-vs-One strategy for multiclass classification"""

    def __init__(self, svm_factory, **svm_params):
        """
        Args:
            svm_factory: Class or function to create binary SVM instances
            **svm_params: Parameters to pass to SVM factory
        """
        self.svm_factory = svm_factory
        self.svm_params = svm_params
        self.classifiers: Dict[Tuple[int, int], BaseSVM] = {}
        self.classes = None
        logger.info(f"Initialized OvO with {svm_factory.__name__}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'OvOMulticlassSVM':
        """Train binary classifiers for all class pairs"""
        self.classes = np.unique(y)
        n_classifiers = len(self.classes) * (len(self.classes) - 1) // 2
        logger.info(f"Training {n_classifiers} binary classifiers for classes: {self.classes}")

        for class_i, class_j in combinations(self.classes, 2):
            logger.debug(f"Training {class_i} vs {class_j}")

            mask = (y == class_i) | (y == class_j)
            X_binary = X[mask]
            y_binary = y[mask].copy()

            logger.debug(f"Binary dataset: {X_binary.shape[0]} samples, "
                        f"class {class_i}: {np.sum(y_binary == class_i)}, "
                        f"class {class_j}: {np.sum(y_binary == class_j)}")

            mask_i = y_binary == class_i
            mask_j = y_binary == class_j
            y_binary[mask_i] = 1
            y_binary[mask_j] = -1

            logger.debug(f"After relabeling: +1: {np.sum(y_binary == 1)}, "
                        f"-1: {np.sum(y_binary == -1)}, unique: {np.unique(y_binary)}")

            clf = self.svm_factory(**self.svm_params)
            clf.fit(X_binary, y_binary)

            self.classifiers[(class_i, class_j)] = clf

        logger.info("OvO training complete")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using voting scheme"""
        n_samples = X.shape[0]
        votes = np.zeros((n_samples, len(self.classes)))

        for (class_i, class_j), clf in self.classifiers.items():
            predictions = clf.predict(X)

            i_idx = np.where(self.classes == class_i)[0][0]
            j_idx = np.where(self.classes == class_j)[0][0]

            votes[predictions == 1, i_idx] += 1
            votes[predictions == -1, j_idx] += 1

        return self.classes[np.argmax(votes, axis=1)]

    def get_all_classifiers(self) -> Dict[Tuple[int, int], BaseSVM]:
        """Return all binary classifiers"""
        return self.classifiers

    def get_classifier_attributes(self, class_i: int, class_j: int) -> Dict:
        """Get attributes for a specific binary classifier"""
        clf = self.classifiers.get((class_i, class_j))
        if clf is None:
            raise ValueError(f"No classifier for {class_i} vs {class_j}")

        w, b = clf.get_hyperplane_params()
        return {
            'classes': (class_i, class_j),
            'support_vectors': clf.get_support_vectors(),
            'num_support_vectors': clf.get_num_support_vectors(),
            'hyperplane_w': w,
            'hyperplane_b': b,
            'margin_width': clf.get_margin_width()
        }

    def get_all_attributes(self) -> List[Dict]:
        """Get attributes for all binary classifiers"""
        attributes = []
        for (class_i, class_j) in self.classifiers.keys():
            attributes.append(self.get_classifier_attributes(class_i, class_j))
        return attributes
