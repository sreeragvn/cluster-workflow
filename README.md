# Clustering Workflow Framework

A scalable and repeatable clustering workflow for tabular data analysis. This framework provides a production-ready ML experimentation pipeline with comprehensive data investigation, multiple clustering algorithms, evaluation metrics, and MLflow tracking.

## Features

- **13 Clustering Algorithms** (11 Traditional + 2 Deep Learning):
  - **Traditional**: K-Means, DBSCAN, Hierarchical, Gaussian Mixture, HDBSCAN, Mean Shift, Spectral, OPTICS, Affinity Propagation, BIRCH, Mini-Batch K-Means
  - **Deep Learning**: Autoencoder + K-Means, Deep Embedded Clustering (DEC)
- **Comprehensive Data Investigation**: Automated EDA with statistics, visualizations, and correlation analysis
- **Flexible Preprocessing**: Handle missing values, outliers, encoding, scaling, and correlated feature removal
- **Automated Hyperparameter Tuning**: Find optimal number of clusters
- **Rich Visualizations**: 2D/3D scatter plots, silhouette analysis, cluster profiles
- **Experiment Tracking**: MLflow integration for tracking experiments
- **Configuration Management**: Hydra for flexible configuration
- **CLI Interface**: Click-based command-line interface
- **Beautiful Terminal Output**: Rich library for colored output, tables, progress bars, and panels
- **Full Reproducibility**: Global random seed control ensures identical results across runs

## Installation

### Prerequisites

- Python 3.9
- uv (recommended) or pip

### Setup

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the repository
cd work-flow-clustering

# Install dependencies
make install

# Or install with development dependencies
make install-dev
```

## Quick Start

### 1. Basic Usage

Run clustering with default configuration (K-Means):

```bash
make run
# or
python main.py
```

### 2. Run Specific Algorithms

```bash
# K-Means with 4 clusters
python main.py --algorithm=kmeans --n-clusters=4

# DBSCAN
make run-dbscan

# Hierarchical clustering
make run-hierarchical

# Run all algorithms
make run-all
```

### 3. Auto-tune Hyperparameters

```bash
python main.py --algorithm=kmeans --auto-tune
```

### 4. Custom Data

```bash
python main.py --data-path=data/raw/your_data.csv --algorithm=kmeans
```

## Project Structure

```
work-flow-clustering/
├── src/
│   ├── data/              # Data loading and preprocessing
│   │   ├── loader.py
│   │   ├── investigation.py
│   │   └── preprocessing.py
│   ├── features/          # Feature engineering
│   │   └── engineering.py
│   ├── models/            # Clustering algorithms
│   │   ├── clustering.py
│   │   └── evaluation.py
│   ├── visualization/     # Plotting and visualization
│   │   └── plots.py
│   └── utils/             # Utilities
│       ├── logger.py
│       └── config.py
├── configs/               # Hydra configuration files
│   ├── config.yaml
│   ├── data/
│   ├── preprocessing/
│   ├── clustering/
│   └── visualization/
├── data/
│   ├── raw/               # Raw data
│   ├── processed/         # Processed data
│   └── results/           # Clustering results
├── logs/                  # Log files
├── notebooks/             # Jupyter notebooks
├── tests/                 # Unit tests
├── main.py                # Entry point
├── Makefile               # Build automation
└── pyproject.toml         # Project dependencies
```

## Configuration

The framework uses Hydra for configuration management. Configuration files are located in `configs/`.

### Main Configuration (`configs/config.yaml`)

```yaml
paths:
  data_dir: "data"
  results_dir: "data/results"

experiment:
  name: "clustering_experiment"
  tracking_uri: "mlruns"

workflow:
  load_data: true
  investigate: true
  preprocess: true
  clustering: true
  evaluation: true
  visualization: true
```

### Override Configuration

```bash
# Override via command line
python main.py data.data_path=custom.csv clustering.n_clusters=5

# Use different algorithm config
python main.py clustering=dbscan
```

## Available Algorithms

### 1. K-Means
```bash
python main.py --algorithm=kmeans --n-clusters=3
```

### 2. DBSCAN
```bash
python main.py --algorithm=dbscan
```

### 3. Hierarchical
```bash
python main.py --algorithm=hierarchical --n-clusters=3
```

### 4. Gaussian Mixture
```bash
python main.py --algorithm=gaussian_mixture --n-clusters=3
```

### 5. HDBSCAN
```bash
python main.py --algorithm=hdbscan
```

### 6. Mean Shift
```bash
python main.py --algorithm=meanshift
```

### 7. Spectral Clustering
```bash
python main.py --algorithm=spectral --n-clusters=3
```

### 8. OPTICS (NEW)
**Ordering Points To Identify Clustering Structure** - Better alternative to DBSCAN
```bash
python main.py --algorithm=optics
```

### 9. Affinity Propagation (NEW)
**Automatically determines number of clusters** - No need to specify k
```bash
python main.py --algorithm=affinity_propagation
```

### 10. BIRCH (NEW)
**Memory-efficient hierarchical clustering** - Great for large datasets
```bash
python main.py --algorithm=birch --n-clusters=3
```

### 11. Mini-Batch K-Means (NEW)
**Faster K-Means variant** - Ideal for large datasets (>10,000 samples)
```bash
python main.py --algorithm=minibatch_kmeans --n-clusters=3
```

### 12. Autoencoder + K-Means (NEW - Deep Learning) 🔥
**Neural network-based feature learning** - Learns non-linear representations then applies K-Means
```bash
python main.py --algorithm=autoencoder_kmeans --n-clusters=3
# Or use Makefile
make run-autoencoder
```
**Requirements**: PyTorch (GPU recommended but optional)

### 13. DEC - Deep Embedded Clustering (NEW - Deep Learning) 🔥
**State-of-the-art deep clustering** - Jointly optimizes features and cluster assignments
```bash
python main.py --algorithm=dec --n-clusters=3
# Or use Makefile
make run-dec
```
**Requirements**: PyTorch (GPU recommended but optional)

## Makefile Commands

```bash
make help              # Show all available commands
make install           # Install dependencies
make format            # Format code with black
make lint              # Run linters (ruff, mypy)
make test              # Run tests
make clean             # Clean generated files
make run               # Run default workflow
make run-kmeans        # Run K-Means
make run-dbscan        # Run DBSCAN
make run-hierarchical  # Run Hierarchical
make run-gmm           # Run Gaussian Mixture
make run-hdbscan       # Run HDBSCAN
make run-meanshift     # Run Mean Shift
make run-spectral      # Run Spectral
make run-optics        # Run OPTICS (NEW)
make run-affinity      # Run Affinity Propagation (NEW)
make run-birch         # Run BIRCH (NEW)
make run-minibatch     # Run Mini-Batch K-Means (NEW)
make run-autoencoder   # Run Autoencoder + K-Means (NEW - Deep Learning)
make run-dec           # Run DEC (NEW - Deep Learning)
make run-all           # Run all 13 algorithms
make compare           # Compare all algorithm results
make compare-latest    # Compare latest 5 runs
make mlflow-ui         # Start MLflow UI
make jupyter           # Start Jupyter notebook
```

## Viewing Results

### MLflow UI

Track all experiments with MLflow:

```bash
make mlflow-ui
# Open http://localhost:5000 in your browser
```

### Results Directory

Results are saved in `data/results/<run_name>/`:

```
<run_name>/
├── config.yaml                    # Run configuration
├── investigation/                 # EDA reports and plots
├── visualizations/                # Clustering visualizations
├── preprocessed_data.csv          # Preprocessed data
├── cluster_labels.csv             # Cluster assignments
└── metrics.csv                    # Evaluation metrics
```

### Compare Algorithm Performance

After running multiple algorithms, compare their performance:

```bash
# Compare all recent algorithm runs (default: last 13)
make compare

# Compare only the latest 5 runs
make compare-latest

# Custom comparison with options
python scripts/compare_algorithms.py --limit 10 --output my_comparison
```

**What you get:**
- **Rich terminal table** showing all metrics side-by-side
- **Comparison visualizations**:
  - Metric comparison bar charts
  - Quality scatter plot (Silhouette vs Davies-Bouldin)
  - Normalized metrics heatmap
- **Markdown report** with:
  - Summary statistics
  - Detailed results table
  - Best performers by each metric
  - Recommendations
- **CSV export** of all comparison data

**Output location:** `data/comparison/`
- `comparison_report.md` - Comprehensive markdown report
- `metrics_comparison.png` - Bar chart comparison
- `quality_scatter.png` - Quality scatter plot
- `metrics_heatmap.png` - Heatmap of normalized metrics
- `comparison_data.csv` - Raw comparison data

**Example:**
```bash
# Run all algorithms then compare
make run-all
make compare
```

## Workflow Steps

1. **Data Loading**: Load tabular data from CSV, Excel, Parquet, or JSON
2. **Data Investigation**:
   - Descriptive statistics
   - Missing value analysis
   - Outlier detection
   - Distribution plots
   - Correlation matrix
3. **Preprocessing**:
   - Handle missing values
   - Remove outliers (optional)
   - Encode categorical features
   - Scale numerical features
4. **Feature Engineering**: Dimensionality reduction, feature selection (optional)
5. **Clustering**: Apply selected algorithm with configured parameters
6. **Evaluation**:
   - Silhouette Coefficient
   - Davies-Bouldin Index
   - Calinski-Harabasz Score
   - Cluster size distribution
7. **Visualization**:
   - 2D/3D scatter plots (PCA, t-SNE, UMAP)
   - Silhouette analysis
   - Cluster profiles
   - Feature distributions by cluster

## Development

### Code Formatting

```bash
make format
```

### Linting

```bash
make lint
```

### Testing

```bash
make test
```

### All Checks

```bash
make check-all
```

## Examples

### Example 1: Basic K-Means

```bash
python main.py --algorithm=kmeans --n-clusters=4
```

### Example 2: Find Optimal K

```bash
python main.py --algorithm=kmeans --auto-tune
```

### Example 3: Remove Correlated Features

```bash
# Enable correlation-based feature removal
python main.py preprocessing.remove_correlated=true preprocessing.correlation_threshold=0.85
```

### Example 4: Custom Configuration

```bash
# Edit configs/config.yaml or configs/preprocessing/default.yaml
python main.py
```

### Example 5: Compare Algorithms

```bash
make run-all
# View results in MLflow UI
make mlflow-ui
```

## Extending the Framework

### Add New Preprocessing Step

Edit `src/data/preprocessing.py` and add your method to the `DataPreprocessor` class.

### Add New Clustering Algorithm

1. Create a new class in `src/models/clustering.py` inheriting from `ClusteringModel`
2. Add configuration file in `configs/clustering/`
3. Update the factory function `create_clustering_model`

### Add New Visualization

Add methods to `src/visualization/plots.py` in the `ClusterVisualizer` class.

## License

This project is licensed under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
