"""Iris dataset loader"""
import logging
import numpy as np
from sklearn.datasets import load_iris
from typing import Tuple


logger = logging.getLogger(__name__)


def load_iris_dataset() -> Tuple[np.ndarray, np.ndarray, list, list]:
    """
    Load the Iris dataset from sklearn

    Returns:
        Tuple of (X, y, feature_names, target_names)
        - X: Feature matrix (150, 4)
        - y: Target labels (150,)
        - feature_names: List of feature names
        - target_names: List of class names
    """
    logger.info("Loading Iris dataset")
    iris = load_iris()

    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names.tolist()

    logger.info(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features, "
                f"{len(target_names)} classes")
    logger.debug(f"Feature names: {feature_names}")
    logger.debug(f"Target names: {target_names}")

    return X, y, feature_names, target_names
