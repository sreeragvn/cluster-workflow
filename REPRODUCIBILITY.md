# Reproducibility Guide

This document explains how this clustering workflow ensures reproducibility of results.

## Overview

The framework implements comprehensive reproducibility measures to ensure that running the same experiment with the same configuration will produce identical results every time.

## Reproducibility Features

### 1. Global Random Seed

The framework sets a global random seed at the start of each experiment:

```yaml
# configs/config.yaml
seed: 42  # Global random seed for reproducibility
```

This seed is applied to:
- **NumPy**: `np.random.seed(cfg.seed)` set in `main.py:setup_experiment()`
- **MLflow Logging**: Seed value logged for every experiment

### 2. Algorithm-Specific Random States

Algorithms that support randomization use the `random_state` parameter:

#### Algorithms with Random State Support

| Algorithm | Config File | Random State | Notes |
|-----------|-------------|--------------|-------|
| K-Means | `kmeans.yaml` | ✅ `random_state: 42` | Centroid initialization |
| Gaussian Mixture | `gaussian_mixture.yaml` | ✅ `random_state: 42` | Component initialization |
| Spectral Clustering | N/A | ✅ Default: 42 | Eigenvector computation |
| DBSCAN | `dbscan.yaml` | ❌ N/A | Deterministic algorithm |
| Hierarchical | `hierarchical.yaml` | ❌ N/A | Deterministic algorithm |
| HDBSCAN | `hdbscan.yaml` | ❌ N/A | Deterministic algorithm |
| Mean Shift | N/A | ❌ N/A | Deterministic algorithm |

### 3. Dimensionality Reduction

All dimensionality reduction operations use the global seed:

- **PCA**: Uses `random_state` from config (passed to visualizer)
- **t-SNE**: Uses `random_state` from config (passed to visualizer)
- **UMAP**: Uses `random_state` from config (passed to visualizer)

### 4. Hyperparameter Tuning

When using `--auto-tune` flag:
- K-Means clustering used for optimization receives `random_state` from config
- Ensures same optimal k is found across runs

### 5. MLflow Experiment Tracking

Every experiment logs:
```python
mlflow.log_param("seed", cfg.seed)
mlflow.log_param("algorithm", cfg.clustering.algorithm)
# ... all other parameters
```

This allows you to:
- Track which seed was used for each experiment
- Reproduce any previous experiment by using the same parameters
- Compare results across different seeds

## How to Ensure Reproducibility

### Method 1: Use Default Configuration

Simply run with default settings:
```bash
python main.py
```

The default seed (42) will be used automatically.

### Method 2: Override Seed via Config

Edit `configs/config.yaml`:
```yaml
seed: 12345  # Your custom seed
```

### Method 3: Multiple Seeds for Validation

Run the same experiment with different seeds to validate stability:

```bash
# Seed 1
python main.py seed=42 experiment.run_name=kmeans_seed42

# Seed 2
python main.py seed=123 experiment.run_name=kmeans_seed123

# Seed 3
python main.py seed=456 experiment.run_name=kmeans_seed456

# Compare results in MLflow UI
make mlflow-ui
```

## Testing Reproducibility

### Automated Test

The test suite includes reproducibility validation:

```python
# tests/test_integration.py
def test_clustering_reproducibility(numerical_data):
    """Test that clustering with same seed produces same results."""
    X = numerical_data.values

    # First run
    model1 = create_clustering_model("kmeans", n_clusters=3, random_state=42)
    labels1 = model1.fit(X)

    # Second run with same seed
    model2 = create_clustering_model("kmeans", n_clusters=3, random_state=42)
    labels2 = model2.fit(X)

    # Labels should be identical
    np.testing.assert_array_equal(labels1, labels2)
```

Run the test:
```bash
uv run pytest tests/test_integration.py::test_clustering_reproducibility -v
```

### Manual Verification

Run the same experiment twice and compare results:

```bash
# Run 1
python main.py --algorithm=kmeans --n-clusters=3
# Note the results directory: data/results/kmeans_TIMESTAMP1/

# Run 2
python main.py --algorithm=kmeans --n-clusters=3
# Note the results directory: data/results/kmeans_TIMESTAMP2/

# Compare cluster labels
diff data/results/kmeans_TIMESTAMP1/cluster_labels.csv \
     data/results/kmeans_TIMESTAMP2/cluster_labels.csv
# Should show NO differences

# Compare metrics
diff data/results/kmeans_TIMESTAMP1/metrics.csv \
     data/results/kmeans_TIMESTAMP2/metrics.csv
# Should show NO differences
```

## Implementation Details

### Code Locations

1. **Global seed setting**: `main.py:56`
   ```python
   def setup_experiment(self):
       np.random.seed(self.cfg.seed)  # Set global numpy seed
   ```

2. **Seed passed to visualizations**: `main.py:282`
   ```python
   visualizer = ClusterVisualizer(X, labels, feature_names, random_state=self.cfg.seed)
   ```

3. **Seed passed to auto-tuning**: `main.py:205`
   ```python
   optimal_k = find_optimal_k(X, k_range, method=..., random_state=self.cfg.seed)
   ```

4. **Seed in algorithm configs**:
   - `configs/clustering/kmeans.yaml:8`
   - `configs/clustering/gaussian_mixture.yaml:8`

### Supported Components

| Component | File | Seed Support |
|-----------|------|--------------|
| Main workflow | `main.py` | ✅ Global seed |
| K-Means | `src/models/clustering.py` | ✅ Via config |
| Gaussian Mixture | `src/models/clustering.py` | ✅ Via config |
| Spectral | `src/models/clustering.py` | ✅ Default 42 |
| Visualization (PCA/t-SNE/UMAP) | `src/visualization/plots.py` | ✅ Passed from config |
| Feature Engineering | `src/features/engineering.py` | ✅ Optional param |
| Auto-tuning | `src/models/evaluation.py` | ✅ Passed from config |

## Limitations

### Non-Deterministic Operations

Some operations may have slight variations due to:

1. **Floating-point arithmetic**: Different CPU architectures may produce slightly different results
2. **Parallel processing**: If using multi-threading, order of operations may vary
3. **BLAS/LAPACK libraries**: Different linear algebra library versions may differ

### Mitigation

To maximize reproducibility:
```bash
# Set number of threads to 1 for complete determinism
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Run workflow
python main.py
```

## Reproducibility Checklist

Before claiming reproducible results:

- [ ] Same Python version (3.9)
- [ ] Same package versions (use `uv.lock` file)
- [ ] Same data file (verify with checksum)
- [ ] Same configuration file
- [ ] Same random seed
- [ ] Same algorithm and parameters
- [ ] Same preprocessing steps

## Best Practices

1. **Version Control Everything**:
   ```bash
   git add configs/ data/raw/ src/
   git commit -m "Experiment configuration for run XYZ"
   ```

2. **Document Seed in Results**:
   - Seed is automatically logged to MLflow
   - Included in saved `config.yaml` for each run

3. **Use Named Experiments**:
   ```bash
   python main.py experiment.run_name=kmeans_final_seed42
   ```

4. **Test Reproducibility**:
   ```bash
   make test  # Runs reproducibility tests
   ```

## Verification

To verify reproducibility is working correctly:

```bash
# Run the reproducibility test
uv run pytest tests/test_integration.py::test_clustering_reproducibility -v

# Expected output:
# tests/test_integration.py::test_clustering_reproducibility PASSED [100%]
```

## Support

If you encounter reproducibility issues:

1. Check that you're using the same:
   - Python version: `python --version`
   - Package versions: `uv pip list`
   - Configuration: `cat configs/config.yaml`

2. Run with verbose logging:
   ```bash
   python main.py --help  # Check all options
   ```

3. Compare MLflow experiment parameters in the UI

## References

- [NumPy Random Seed Documentation](https://numpy.org/doc/stable/reference/random/generated/numpy.random.seed.html)
- [Scikit-learn Random State](https://scikit-learn.org/stable/glossary.html#term-random_state)
- [MLflow Experiment Tracking](https://mlflow.org/docs/latest/tracking.html)
