"""Abstract base class for SVM implementations"""
from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np


class BaseSVM(ABC):
    """Abstract base class defining SVM interface"""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BaseSVM':
        """Train the SVM model"""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        pass

    @abstractmethod
    def get_support_vectors(self) -> np.ndarray:
        """Return support vectors"""
        pass

    @abstractmethod
    def get_hyperplane_params(self) -> Tuple[np.ndarray, float]:
        """Return hyperplane weights and bias (w, b)"""
        pass

    @abstractmethod
    def get_margin_width(self) -> float:
        """Return margin width (2/||w||)"""
        pass

    @abstractmethod
    def get_num_support_vectors(self) -> int:
        """Return number of support vectors"""
        pass
