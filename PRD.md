# Product Requirements Document: Iris SVM Classifier

## 1. Overview

Implement and compare two SVM approaches for Iris dataset (3-class) classification using One-vs-One multiclass strategy.

## 2. Functional Requirements

### 2.1 Data Processing
- Load Iris dataset (150 samples, 4 features, 3 classes)
- Apply StandardScaler normalization
- Split into train (70%) and test (30%) sets
- Use stratified sampling to maintain class distribution

### 2.2 Model Training
- **Sklearn SVM**: Linear kernel, C=1.0, using OvO strategy
- **Custom SVM**: Implement dual QP formulation using quadprog, linear kernel, C=1.0, using OvO strategy
- Train 3 binary classifiers for each implementation

### 2.3 Performance Metrics
- Accuracy and F1-score (macro and micro averaged)
- Training time and prediction time
- Memory usage during training (using tracemalloc)

### 2.4 SVM Attributes (per binary classifier)
- Margin width: 2/||w||
- Hyperplane parameters: weight vector w, bias b
- Support vectors: count and coordinates
- Number of support vectors

### 2.5 Visualizations
- Decision boundaries: 2D plots using PCA projection
- Confusion matrices: Heatmaps for both implementations
- Performance comparison: Bar charts for metrics

### 2.6 Comparison
- Prediction consistency: % of matching predictions
- Performance metrics: Side-by-side comparison table
- Attribute comparison: Compare margins and support vectors

## 3. Non-Functional Requirements

### 3.1 Code Quality
- All files ≤200 lines
- Follow SOLID principles
- Comprehensive logging in all modules
- Type hints for function signatures
- Docstrings for all public functions/classes

### 3.2 Package Structure
- Every module must be a proper Python package with __init__.py
- Use relative imports within package
- No absolute paths, use path resolution functions

### 3.3 Dependencies
- Use `uv` package manager
- Core: numpy, scikit-learn, quadprog, pandas
- Visualization: matplotlib, seaborn
- Dev: pytest, pytest-cov, black, mypy

### 3.4 Output Management
- Save all outputs to output/ folder
- Separate subdirectories for visualizations, metrics, logs

## 4. Success Criteria

- Both implementations achieve >90% accuracy on test set
- Prediction consistency between implementations >95%
- All SVM attributes correctly extracted and displayed
- All visualizations generated successfully
- All files ≤200 lines
- Complete documentation (README, PRD, TASKS)

## 5. Technical Constraints

- Python 3.9+
- Linear kernel only
- One-vs-One multiclass strategy
- quadprog for QP solver
