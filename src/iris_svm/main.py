"""Main pipeline orchestration"""
import logging
import time
import tracemalloc
import json
from .utils.logger import setup_logging
from .utils.paths import get_visualizations_dir, get_metrics_dir
from .data.loader import load_iris_dataset
from .data.preprocessor import preprocess_data
from .models.sklearn_svm import SklearnSVM
from .models.custom_svm import CustomSVM
from .models.ovo_strategy import OvOMulticlassSVM
from .analysis.metrics import calculate_all_metrics
from .analysis.svm_attributes import extract_svm_attributes, print_attributes_summary
from .analysis.comparison import compare_predictions, compare_performance
from .visualization.decision_boundary import plot_decision_boundaries
from .visualization.confusion_matrix import plot_confusion_matrices
from .visualization.performance_charts import plot_performance_comparison


def main():
    """Main execution pipeline"""
    logger = setup_logging(level=logging.DEBUG)
    logger.info("=" * 70)
    logger.info("Starting Iris SVM Classification Project")
    logger.info("=" * 70)

    logger.info("Step 1: Loading Iris dataset")
    X, y, feature_names, target_names = load_iris_dataset()

    logger.info("Step 2: Preprocessing data")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

    logger.info("Step 3: Training sklearn SVM (OvO)")
    tracemalloc.start()
    start_time = time.time()

    sklearn_model = OvOMulticlassSVM(
        svm_factory=SklearnSVM,
        kernel='linear',
        C=1.0
    )
    sklearn_model.fit(X_train, y_train)

    sklearn_train_time = time.time() - start_time
    sklearn_train_memory = tracemalloc.get_traced_memory()[1] / 1024 / 1024
    tracemalloc.stop()

    logger.info(f"Sklearn: {sklearn_train_time:.4f}s, {sklearn_train_memory:.2f}MB")

    logger.info("Step 4: Training custom SVM (OvO)")
    tracemalloc.start()
    start_time = time.time()

    custom_model = OvOMulticlassSVM(
        svm_factory=CustomSVM,
        C=1.0,
        kernel='linear'
    )
    custom_model.fit(X_train, y_train)

    custom_train_time = time.time() - start_time
    custom_train_memory = tracemalloc.get_traced_memory()[1] / 1024 / 1024
    tracemalloc.stop()

    logger.info(f"Custom: {custom_train_time:.4f}s, {custom_train_memory:.2f}MB")

    logger.info("Step 5: Making predictions")
    start_time = time.time()
    sklearn_pred = sklearn_model.predict(X_test)
    sklearn_pred_time = time.time() - start_time

    start_time = time.time()
    custom_pred = custom_model.predict(X_test)
    custom_pred_time = time.time() - start_time

    logger.info("Step 6: Calculating performance metrics")
    sklearn_metrics = calculate_all_metrics(
        y_test, sklearn_pred,
        sklearn_train_time, sklearn_pred_time, sklearn_train_memory
    )

    custom_metrics = calculate_all_metrics(
        y_test, custom_pred,
        custom_train_time, custom_pred_time, custom_train_memory
    )

    logger.info("Step 7: Extracting SVM attributes")
    sklearn_attrs = extract_svm_attributes(sklearn_model, "sklearn")
    custom_attrs = extract_svm_attributes(custom_model, "custom")

    logger.info("Step 8: Comparing implementations")
    consistency = compare_predictions(sklearn_pred, custom_pred)
    performance_comparison = compare_performance(sklearn_metrics, custom_metrics)

    print(f"\nPrediction Consistency: {consistency['match_percentage']:.2f}%")
    print("\nPerformance Comparison:")
    print(performance_comparison.to_string(index=False))

    print_attributes_summary(sklearn_attrs)
    print_attributes_summary(custom_attrs)

    logger.info("Step 9: Generating visualizations")
    viz_dir = get_visualizations_dir()

    plot_decision_boundaries(
        X_train, y_train, X_test, y_test,
        sklearn_model, custom_model,
        feature_names, target_names,
        viz_dir
    )

    plot_confusion_matrices(
        y_test, sklearn_pred, custom_pred,
        target_names, viz_dir
    )

    plot_performance_comparison(
        sklearn_metrics, custom_metrics, viz_dir
    )

    logger.info("Step 10: Saving results")
    metrics_dir = get_metrics_dir()

    results = {
        'sklearn_metrics': sklearn_metrics,
        'custom_metrics': custom_metrics,
        'sklearn_attributes': sklearn_attrs,
        'custom_attributes': custom_attrs,
        'consistency': consistency
    }

    with open(metrics_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    performance_comparison.to_csv(metrics_dir / 'performance_comparison.csv', index=False)

    logger.info("=" * 70)
    logger.info("Pipeline complete!")
    logger.info(f"Visualizations saved to: {viz_dir}")
    logger.info(f"Metrics saved to: {metrics_dir}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
