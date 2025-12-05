"""Decision boundary visualization"""
import logging
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from pathlib import Path


logger = logging.getLogger(__name__)


def plot_decision_boundaries(
    X_train, y_train, X_test, y_test,
    sklearn_model, custom_model,
    feature_names, target_names,
    output_dir: Path
):
    """
    Plot 2D decision boundaries using PCA projection

    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        sklearn_model: Trained sklearn OvO model
        custom_model: Trained custom OvO model
        feature_names: Feature names
        target_names: Class names
        output_dir: Output directory for plots
    """
    logger.info("Generating decision boundary plots")

    pca = PCA(n_components=2)
    X_train_2d = pca.fit_transform(X_train)
    X_test_2d = pca.transform(X_test)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, (model, title) in enumerate([
        (sklearn_model, 'Sklearn SVM'),
        (custom_model, 'Custom SVM')
    ]):
        ax = axes[idx]

        x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
        y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1

        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 200),
            np.linspace(y_min, y_max, 200)
        )

        Z = model.predict(pca.inverse_transform(np.c_[xx.ravel(), yy.ravel()]))
        Z = Z.reshape(xx.shape)

        ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
        ax.scatter(X_train_2d[:, 0], X_train_2d[:, 1], c=y_train,
                  cmap='viridis', edgecolors='black', s=50, alpha=0.7)
        ax.scatter(X_test_2d[:, 0], X_test_2d[:, 1], c=y_test,
                  cmap='viridis', edgecolors='red', s=100, marker='s',
                  alpha=0.7, label='Test')

        ax.set_title(f'{title} Decision Boundary (PCA)')
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        ax.legend()

    plt.tight_layout()
    output_path = output_dir / 'decision_boundaries.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Decision boundary plot saved to {output_path}")
