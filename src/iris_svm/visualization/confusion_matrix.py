"""Confusion matrix visualization"""
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from pathlib import Path


logger = logging.getLogger(__name__)


def plot_confusion_matrices(
    y_test, sklearn_pred, custom_pred,
    target_names,
    output_dir: Path
):
    """
    Plot confusion matrices for both implementations

    Args:
        y_test: True test labels
        sklearn_pred: Predictions from sklearn SVM
        custom_pred: Predictions from custom SVM
        target_names: Class names
        output_dir: Output directory for plots
    """
    logger.info("Generating confusion matrix plots")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, (pred, title) in enumerate([
        (sklearn_pred, 'Sklearn SVM'),
        (custom_pred, 'Custom SVM')
    ]):
        ax = axes[idx]

        cm = confusion_matrix(y_test, pred)

        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names,
            yticklabels=target_names,
            ax=ax, cbar=True
        )

        ax.set_title(f'{title} Confusion Matrix')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')

    plt.tight_layout()
    output_path = output_dir / 'confusion_matrices.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Confusion matrix plot saved to {output_path}")
