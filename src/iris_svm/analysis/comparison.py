"""Comparison between sklearn and custom SVM implementations"""
import logging
import numpy as np
from typing import Dict
import pandas as pd


logger = logging.getLogger(__name__)


def compare_predictions(sklearn_pred: np.ndarray, custom_pred: np.ndarray) -> Dict:
    """
    Compare predictions between sklearn and custom implementations

    Args:
        sklearn_pred: Predictions from sklearn SVM
        custom_pred: Predictions from custom SVM

    Returns:
        Dictionary with comparison metrics
    """
    matches = np.sum(sklearn_pred == custom_pred)
    total = len(sklearn_pred)
    match_percentage = (matches / total) * 100

    comparison = {
        'total_samples': total,
        'matching_predictions': int(matches),
        'mismatching_predictions': int(total - matches),
        'match_percentage': match_percentage
    }

    logger.info(f"Prediction consistency: {match_percentage:.2f}% "
                f"({matches}/{total} matching)")

    return comparison


def compare_performance(sklearn_metrics: Dict, custom_metrics: Dict) -> pd.DataFrame:
    """
    Create side-by-side comparison of performance metrics

    Args:
        sklearn_metrics: Metrics from sklearn SVM
        custom_metrics: Metrics from custom SVM

    Returns:
        DataFrame with side-by-side comparison
    """
    comparison_data = []

    for key in sklearn_metrics.keys():
        sklearn_val = sklearn_metrics[key]
        custom_val = custom_metrics[key]

        if isinstance(sklearn_val, float):
            diff = custom_val - sklearn_val
            comparison_data.append({
                'Metric': key,
                'Sklearn': f"{sklearn_val:.4f}",
                'Custom': f"{custom_val:.4f}",
                'Difference': f"{diff:+.4f}"
            })
        else:
            comparison_data.append({
                'Metric': key,
                'Sklearn': str(sklearn_val),
                'Custom': str(custom_val),
                'Difference': '-'
            })

    df = pd.DataFrame(comparison_data)
    logger.info("Performance comparison table created")

    return df
