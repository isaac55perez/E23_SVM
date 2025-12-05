"""Performance comparison charts"""
import logging
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict


logger = logging.getLogger(__name__)


def plot_performance_comparison(
    sklearn_metrics: Dict,
    custom_metrics: Dict,
    output_dir: Path
):
    """
    Plot performance comparison charts

    Args:
        sklearn_metrics: Metrics from sklearn SVM
        custom_metrics: Metrics from custom SVM
        output_dir: Output directory for plots
    """
    logger.info("Generating performance comparison charts")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics_to_plot = [
        ('accuracy', 'Accuracy', axes[0, 0]),
        ('f1_macro', 'F1 Score (Macro)', axes[0, 1]),
        ('train_time', 'Training Time (s)', axes[1, 0]),
        ('memory_mb', 'Memory Usage (MB)', axes[1, 1])
    ]

    for metric_key, title, ax in metrics_to_plot:
        sklearn_val = sklearn_metrics[metric_key]
        custom_val = custom_metrics[metric_key]

        x = np.arange(2)
        width = 0.5

        bars = ax.bar(x, [sklearn_val, custom_val], width, color=['#1f77b4', '#ff7f0e'])

        ax.set_ylabel(title)
        ax.set_title(f'{title} Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(['Sklearn', 'Custom'])

        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}' if height < 10 else f'{height:.2f}',
                   ha='center', va='bottom')

    plt.tight_layout()
    output_path = output_dir / 'performance_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Performance comparison chart saved to {output_path}")
