# Iris SVM Classification Project

A comprehensive implementation comparing sklearn SVM with custom SVM (using quadprog QP solver) for Iris dataset classification using One-vs-One multiclass strategy.

## Features

- Two SVM implementations:
  - **Sklearn SVM**: Using scikit-learn's SVC
  - **Custom SVM**: Using quadprog QP solver to solve dual optimization problem
- **One-vs-One (OvO)** multiclass strategy for 3 Iris classes
- Comprehensive performance metrics: accuracy, F1-score, training/prediction time, memory usage
- SVM attribute extraction: margin width, hyperplane parameters, support vectors
- Detailed visualizations: decision boundaries, confusion matrices, performance comparison
- Consistency analysis between implementations

## Project Structure

```
E22/
├── pyproject.toml              # Dependencies and project configuration
├── README.md                   # This file
├── PRD.md                      # Product requirements document
├── TASKS.md                    # Implementation task breakdown
├── output/                     # Generated outputs
│   ├── visualizations/        # Decision boundaries, confusion matrices, charts
│   ├── metrics/               # Performance metrics and comparison data
│   └── logs/                  # Execution logs
└── src/iris_svm/              # Main package
    ├── main.py                # Pipeline orchestration
    ├── data/                  # Data loading and preprocessing
    ├── models/                # SVM implementations (sklearn, custom, OvO)
    ├── analysis/              # Metrics and attribute extraction
    ├── visualization/         # Plotting functions
    └── utils/                 # Logging and path utilities
```

## Installation

Using `uv` package manager:

```bash
uv pip install -e .
```

Or using standard pip:

```bash
pip install -e .
```

## Usage

Run the complete pipeline:

```bash
python -m src.iris_svm.main
```

Or from the src directory:

```bash
cd src
python -m iris_svm.main
```

## Output

The pipeline generates:

1. **Visualizations** (`output/visualizations/`):
   - `decision_boundaries.png`: 2D decision boundaries using PCA
   - `confusion_matrices.png`: Confusion matrices for both implementations
   - `performance_comparison.png`: Performance metric comparison charts

2. **Metrics** (`output/metrics/`):
   - `results.json`: Complete results including metrics and SVM attributes
   - `performance_comparison.csv`: Side-by-side metric comparison

3. **Logs** (`output/logs/`):
   - Timestamped log files for each execution

## Results

### Performance Metrics

Both implementations were evaluated on the Iris dataset (105 train, 45 test samples):

| Metric | Sklearn SVM | Custom SVM | Difference |
|--------|-------------|------------|------------|
| **Accuracy** | 91.11% | 91.11% | 0.00% |
| **F1-Score (Macro)** | 91.07% | 91.07% | 0.00% |
| **F1-Score (Micro)** | 91.11% | 91.11% | 0.00% |
| **Training Time** | 2.80 ms | 5.06 ms | +2.26 ms |
| **Prediction Time** | 0.27 ms | 0.04 ms | -0.23 ms |
| **Memory Usage** | 0.05 MB | 0.44 MB | +0.39 MB |

**Prediction Consistency:** 100% (45/45 matching predictions)

### SVM Attributes

#### Sklearn SVM
- **Binary Classifiers:** 3 (One-vs-One strategy)
- **Total Unique Support Vectors:** 21
- **Average Margin Width:** 1.660
- **Margin Width Range:** 0.653 - 2.887

**Per-Classifier Details:**
- **Class 0 vs 1:** 3 SVs, margin=1.439, ||w||=1.389, b=-1.553
- **Class 0 vs 2:** 3 SVs, margin=2.887, ||w||=0.693, b=-0.279
- **Class 1 vs 2:** 18 SVs, margin=0.653, ||w||=3.061, b=2.743

#### Custom SVM (Quadprog)
- **Binary Classifiers:** 3 (One-vs-One strategy)
- **Total Unique Support Vectors:** 21
- **Average Margin Width:** 1.660
- **Margin Width Range:** 0.654 - 2.887

**Per-Classifier Details:**
- **Class 0 vs 1:** 3 SVs, margin=1.439, ||w||=1.389, b=-1.553
- **Class 0 vs 2:** 3 SVs, margin=2.887, ||w||=0.693, b=-0.279
- **Class 1 vs 2:** 19 SVs, margin=0.654, ||w||=3.060, b=2.742

### Key Observations

1. **Identical Classification Performance:** Both implementations achieve exactly the same accuracy (91.11%) and F1-scores, demonstrating correct implementation of the SVM algorithm.

2. **Perfect Prediction Consistency:** 100% agreement between sklearn and custom implementations on all 45 test samples validates the custom QP solver implementation.

3. **Similar SVM Attributes:** Both implementations identify nearly identical:
   - Support vectors (21 total)
   - Margin widths (avg ~1.66)
   - Hyperplane parameters (w, b)

4. **Performance Trade-offs:**
   - Custom SVM is ~1.8x slower in training but ~6.7x faster in prediction
   - Custom SVM uses ~8.9x more memory during training
   - Both implementations are highly efficient for this dataset size

### Visualizations

All visualizations are saved to `output/visualizations/`:

1. **Decision Boundaries** (`decision_boundaries.png`):
   - 2D visualization using PCA projection
   - Shows decision regions for both implementations
   - Training points (circles) and test points (squares) marked
   - Support vectors highlighted

2. **Confusion Matrices** (`confusion_matrices.png`):
   - Side-by-side heatmaps for both implementations
   - Shows classification performance per class
   - Both achieve 4/45 misclassifications on test set

3. **Performance Comparison** (`performance_comparison.png`):
   - Bar charts comparing:
     - Accuracy
     - F1-Score (Macro)
     - Training Time
     - Memory Usage

### Logs

Execution logs are saved to `output/logs/` with timestamps. Each log contains:
- Dataset loading and preprocessing steps
- Training progress for all 3 binary classifiers
- SVM attribute extraction details
- Performance metrics calculation
- Visualization generation status

Example log snippet:
```
2025-12-05 00:12:21 - iris_svm - INFO - Starting Iris SVM Classification Project
2025-12-05 00:12:21 - iris_svm - INFO - Dataset loaded: 150 samples, 4 features, 3 classes
2025-12-05 00:12:21 - iris_svm - INFO - Train: 105 samples, Test: 45 samples
2025-12-05 00:12:21 - iris_svm - INFO - Sklearn: 0.0028s, 0.05MB
2025-12-05 00:12:21 - iris_svm - INFO - Custom: 0.0051s, 0.44MB
2025-12-05 00:12:21 - iris_svm - INFO - Prediction consistency: 100.00%
```

### Complete Results

Full results including all hyperplane parameters and support vector coordinates are available in:
- `output/metrics/results.json` - Complete JSON with all attributes
- `output/metrics/performance_comparison.csv` - Side-by-side metric comparison

## Technical Details

### Custom SVM Implementation
Solves the dual QP problem:
```
min (1/2) α^T Q α - 1^T α
subject to: y^T α = 0, 0 <= α_i <= C
```

Where Q_ij = y_i * y_j * K(x_i, x_j)

### One-vs-One Strategy
For 3 classes, creates 3 binary classifiers:
- Class 0 vs Class 1
- Class 0 vs Class 2
- Class 1 vs Class 2

Final prediction uses voting across all classifiers.

## Requirements

See `pyproject.toml` for complete dependencies.

## Development

Run tests:
```bash
pytest tests/
```

Format code:
```bash
black src/ tests/
```

Type checking:
```bash
mypy src/
```
