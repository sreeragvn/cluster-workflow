# Quick Start Guide

Get up and running with the clustering workflow in 5 minutes!

## Step 1: Install Dependencies

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install project dependencies
make install
```

## Step 2: Run Your First Clustering

```bash
# Run K-Means clustering with default settings
python main.py

# Or use the Makefile
make run
```

This will:
- Load the crime data from `data/raw/crime_data.csv`
- Perform exploratory data analysis
- Preprocess the data
- Run K-Means clustering
- Generate evaluation metrics
- Create visualizations
- Save results to `data/results/`

## Step 3: View Results

### Option A: Check the results directory

```bash
ls data/results/
# Find the latest run directory (named with timestamp)
# Inside you'll find:
#   - investigation/: EDA plots and statistics
#   - visualizations/: Clustering plots
#   - metrics.csv: Performance metrics
#   - cluster_labels.csv: Cluster assignments
```

### Option B: Use MLflow UI

```bash
make mlflow-ui
# Open http://localhost:5000 in your browser
```

## Step 4: Try Different Algorithms

```bash
# K-Means with auto-tuning
python main.py --algorithm=kmeans --auto-tune

# DBSCAN
python main.py --algorithm=dbscan

# Hierarchical clustering
python main.py --algorithm=hierarchical --n-clusters=4

# Run all algorithms and compare
make run-all
```

## Step 5: Use Your Own Data

```bash
# 1. Place your CSV file in data/raw/
cp /path/to/your/data.csv data/raw/

# 2. Run clustering
python main.py --data-path=data/raw/your_data.csv --algorithm=kmeans

# 3. Adjust preprocessing if needed
# Edit configs/preprocessing/default.yaml
```

## Common Commands

```bash
# Show all available commands
make help

# Format code
make format

# Run linters
make lint

# Clean generated files
make clean

# Start Jupyter notebook
make jupyter
```

## Configuration Examples

### Example 1: Change number of clusters

```bash
python main.py --algorithm=kmeans --n-clusters=5
```

### Example 2: Skip data investigation

Edit `configs/config.yaml`:
```yaml
workflow:
  load_data: true
  investigate: false  # Skip EDA
  preprocess: true
  clustering: true
  evaluation: true
  visualization: true
```

### Example 3: Adjust preprocessing

Edit `configs/preprocessing/default.yaml`:
```yaml
scale_features: true
scaling_method: "minmax"  # Change from 'standard' to 'minmax'
remove_outliers: true      # Enable outlier removal
outlier_threshold: 1.5
```

### Example 4: Configure DBSCAN

Edit `configs/clustering/dbscan.yaml`:
```yaml
algorithm: "dbscan"
eps: 0.3        # Adjust neighborhood size
min_samples: 10 # Adjust minimum samples
```

## Programmatic Usage

You can also use the framework programmatically. See `notebooks/example_usage.py`:

```python
from src.data.loader import DataLoader
from src.models.clustering import create_clustering_model

# Load data
loader = DataLoader("data/raw/crime_data.csv")
df = loader.load()

# Create and fit model
model = create_clustering_model("kmeans", n_clusters=3)
labels = model.fit(df.values)
```

## Next Steps

1. **Explore the codebase**: Check out the `src/` directory to understand the implementation
2. **Read the full README**: See `README.md` for detailed documentation
3. **Review CLAUDE.md**: Understand the project architecture
4. **Try different configurations**: Experiment with preprocessing and clustering parameters
5. **Add your own algorithms**: Extend `src/models/clustering.py`

## Troubleshooting

### Issue: Import errors

**Solution**: Make sure you've installed dependencies:
```bash
make install
```

### Issue: Data not found

**Solution**: Check that your data file exists:
```bash
ls data/raw/
```

### Issue: Visualization errors

**Solution**: Make sure matplotlib backend is configured:
```bash
export MPLBACKEND=Agg  # For headless environments
```

### Issue: MLflow tracking errors

**Solution**: MLflow tracking directory might be locked:
```bash
rm -rf mlruns/.trash
```

## Getting Help

- Review the full documentation in `README.md`
- Check the example in `notebooks/example_usage.py`
- Look at configuration files in `configs/`
- Read the CLAUDE.md for architecture details

Happy clustering! 🎯
