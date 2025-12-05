"""Performance metrics calculation"""
import logging
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from typing import Dict


logger = logging.getLogger(__name__)


def calculate_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_time: float,
    pred_time: float,
    memory: float
) -> Dict:
    """
    Calculate comprehensive performance metrics

    Args:
        y_true: True labels
        y_pred: Predicted labels
        train_time: Training time in seconds
        pred_time: Prediction time in seconds
        memory: Peak memory usage in MB

    Returns:
        Dictionary containing all metrics
    """
    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_micro = f1_score(y_true, y_pred, average='micro')

    metrics = {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_micro': f1_micro,
        'train_time': train_time,
        'pred_time': pred_time,
        'memory_mb': memory
    }

    logger.info(f"Metrics: accuracy={accuracy:.4f}, f1_macro={f1_macro:.4f}, "
               f"f1_micro={f1_micro:.4f}")
    logger.debug(f"Timing: train={train_time:.4f}s, pred={pred_time:.4f}s")
    logger.debug(f"Memory: {memory:.2f}MB")

    return metrics
