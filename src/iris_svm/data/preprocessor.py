"""Data preprocessing utilities"""
import logging
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple


logger = logging.getLogger(__name__)


def preprocess_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.3,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Preprocess data: scale features and split into train/test

    Args:
        X: Feature matrix
        y: Target labels
        test_size: Proportion of test set (default: 0.3)
        random_state: Random seed (default: 42)

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, scaler)
    """
    logger.info(f"Preprocessing data: test_size={test_size}, random_state={random_state}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info(f"Train set: {X_train.shape[0]} samples")
    logger.info(f"Test set: {X_test.shape[0]} samples")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    logger.info("Features scaled using StandardScaler")

    return X_train, X_test, y_train, y_test, scaler
