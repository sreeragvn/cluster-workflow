# Clustering Algorithms Guide

This document provides detailed information about all 13 clustering algorithms available in the framework (11 traditional + 2 deep learning).

## Algorithm Comparison Table

| Algorithm | Type | Needs K? | Handles Noise? | Scalability | Best Use Case |
|-----------|------|----------|----------------|-------------|---------------|
| K-Means (K-Means++) | Centroid | ✅ Yes | ❌ No | Excellent | Spherical clusters, large datasets |
| Mini-Batch K-Means | Centroid | ✅ Yes | ❌ No | Excellent | Very large datasets (>10K samples) |
| DBSCAN | Density | ❌ No | ✅ Yes | Good | Arbitrary shapes, noise detection |
| OPTICS | Density | ❌ No | ✅ Yes | Good | Variable density clusters |
| HDBSCAN | Density | ❌ No | ✅ Yes | Good | Hierarchical density-based |
| Hierarchical | Hierarchical | ✅ Yes | ❌ No | Fair | Dendrograms, nested clusters |
| BIRCH | Hierarchical | ✅ Yes | ❌ No | Excellent | Large datasets, incremental |
| Gaussian Mixture | Probabilistic | ✅ Yes | ❌ No | Good | Soft clustering, overlapping clusters |
| Spectral | Graph-based | ✅ Yes | ❌ No | Fair | Non-convex clusters |
| Mean Shift | Density | ❌ No | ❌ No | Poor | Few clusters, small datasets |
| Affinity Propagation | Graph-based | ❌ No | ❌ No | Poor | Unknown cluster count, exemplars |
| **Autoencoder + K-Means** | **Deep Learning** | ✅ Yes | ❌ No | Good | High-dimensional data, learned features |
| **DEC** | **Deep Learning** | ✅ Yes | ❌ No | Good | Joint feature learning + clustering |

## Detailed Algorithm Descriptions

### 1. K-Means with K-Means++
**Type**: Centroid-based partitioning

**How it works**: Iteratively assigns points to the nearest centroid and updates centroids. Uses **K-Means++** initialization which intelligently selects initial centroids to speed up convergence and improve results.

**K-Means++ Initialization**:
- Selects first centroid randomly
- Each subsequent centroid is chosen with probability proportional to distance from existing centroids
- Results in better spread of initial centroids
- Significantly reduces sensitivity to initialization

**Pros**:
- ✅ Fast and scalable
- ✅ Simple to understand
- ✅ Works well with spherical clusters
- ✅ K-Means++ initialization improves convergence and results

**Cons**:
- ❌ Requires specifying k
- ❌ Assumes spherical clusters
- ❌ Poor with outliers

**Best for**: Large datasets with well-separated, spherical clusters

**Parameters**:
- `n_clusters`: Number of clusters (default: 3)
- `init`: Initialization method - 'k-means++' (default, recommended) or 'random'
- `max_iter`: Maximum iterations (default: 300)
- `n_init`: Number of initializations (default: 10)

**Example**:
```bash
python main.py --algorithm=kmeans --n-clusters=5
# K-Means++ is the default initialization method
```

---

### 2. Mini-Batch K-Means (NEW)
**Type**: Centroid-based partitioning (optimized)

**How it works**: Like K-Means but uses mini-batches for faster computation.

**Pros**:
- ✅ Much faster than K-Means (3-10x speedup)
- ✅ Lower memory footprint
- ✅ Suitable for streaming data

**Cons**:
- ❌ Slightly less accurate than standard K-Means
- ❌ Still requires specifying k

**Best for**: Very large datasets (>10,000 samples) where speed is critical

**Parameters**:
- `n_clusters`: Number of clusters (default: 3)
- `batch_size`: Mini-batch size (default: 100)
- `max_iter`: Maximum iterations (default: 100)

**Example**:
```bash
python main.py --algorithm=minibatch_kmeans --n-clusters=5
```

---

### 3. DBSCAN
**Type**: Density-based

**How it works**: Groups points that are closely packed together, marking outliers as noise.

**Pros**:
- ✅ Doesn't require k
- ✅ Finds arbitrary-shaped clusters
- ✅ Robust to outliers (marks them as noise)

**Cons**:
- ❌ Struggles with varying densities
- ❌ Sensitive to parameters (eps, min_samples)
- ❌ Poor with high-dimensional data

**Best for**: Spatial data, outlier detection, unknown cluster count

**Parameters**:
- `eps`: Maximum distance between neighbors (default: 0.5)
- `min_samples`: Minimum points to form cluster (default: 5)

**Example**:
```bash
python main.py --algorithm=dbscan
```

---

### 4. OPTICS (NEW)
**Type**: Density-based (improved DBSCAN)

**How it works**: Orders points to identify clustering structure at multiple densities.

**Pros**:
- ✅ Doesn't require k
- ✅ Handles variable density clusters
- ✅ More robust than DBSCAN
- ✅ Produces reachability plot for analysis

**Cons**:
- ❌ Slower than DBSCAN
- ❌ Still requires min_samples parameter

**Best for**: Datasets with varying densities, hierarchical density-based clustering

**Parameters**:
- `min_samples`: Minimum points in neighborhood (default: 5)
- `max_eps`: Maximum epsilon (default: infinity)
- `cluster_method`: Extraction method (default: "xi")

**Example**:
```bash
python main.py --algorithm=optics
```

---

### 5. HDBSCAN
**Type**: Hierarchical density-based

**How it works**: Builds a hierarchy of clusters using density and extracts stable clusters.

**Pros**:
- ✅ Doesn't require k
- ✅ Handles noise well
- ✅ Finds clusters of varying densities
- ✅ More robust parameter selection than DBSCAN

**Cons**:
- ❌ Computationally expensive
- ❌ Complex parameter tuning

**Best for**: Complex datasets with varying densities and noise

**Parameters**:
- `min_cluster_size`: Minimum cluster size (default: 5)
- `min_samples`: Conservative clustering (default: 5)

**Example**:
```bash
python main.py --algorithm=hdbscan
```

---

### 6. Hierarchical
**Type**: Agglomerative hierarchical

**How it works**: Builds a tree of clusters by iteratively merging closest clusters.

**Pros**:
- ✅ Produces dendrogram for visualization
- ✅ No need to specify k upfront
- ✅ Deterministic results

**Cons**:
- ❌ Slow for large datasets (O(n²))
- ❌ High memory usage
- ❌ Sensitive to noise

**Best for**: Small to medium datasets, when hierarchy is important

**Parameters**:
- `n_clusters`: Number of clusters (default: 3)
- `linkage`: Linkage criterion (default: "ward")

**Example**:
```bash
python main.py --algorithm=hierarchical --n-clusters=4
```

---

### 7. BIRCH (NEW)
**Type**: Hierarchical (memory-efficient)

**How it works**: Uses Clustering Feature Tree for incremental and memory-efficient clustering.

**Pros**:
- ✅ Very memory efficient
- ✅ Fast - single scan of data
- ✅ Works with large datasets
- ✅ Incremental clustering support

**Cons**:
- ❌ Assumes spherical clusters
- ❌ Parameter tuning can be complex

**Best for**: Large datasets that don't fit in memory

**Parameters**:
- `n_clusters`: Number of clusters (default: 3)
- `threshold`: Subcluster radius (default: 0.5)
- `branching_factor`: Maximum CF subclusters (default: 50)

**Example**:
```bash
python main.py --algorithm=birch --n-clusters=5
```

---

### 8. Gaussian Mixture
**Type**: Probabilistic model-based

**How it works**: Models data as mixture of Gaussian distributions.

**Pros**:
- ✅ Soft clustering (probability of membership)
- ✅ Flexible cluster shapes (ellipsoidal)
- ✅ Can model overlapping clusters

**Cons**:
- ❌ Requires specifying k
- ❌ Sensitive to initialization
- ❌ Assumes Gaussian distributions

**Best for**: Overlapping clusters, probabilistic assignments

**Parameters**:
- `n_components`: Number of mixture components (default: 3)
- `covariance_type`: Covariance type (default: "full")

**Example**:
```bash
python main.py --algorithm=gaussian_mixture --n-clusters=4
```

---

### 9. Spectral
**Type**: Graph-based

**How it works**: Uses eigenvalues of similarity matrix to reduce dimensions before clustering.

**Pros**:
- ✅ Handles non-convex clusters
- ✅ Works with complex cluster shapes
- ✅ Good for image segmentation

**Cons**:
- ❌ Computationally expensive (O(n³))
- ❌ Requires k
- ❌ Doesn't scale well

**Best for**: Small datasets with non-convex clusters

**Parameters**:
- `n_clusters`: Number of clusters (default: 3)
- `affinity`: Kernel type (default: "rbf")

**Example**:
```bash
python main.py --algorithm=spectral --n-clusters=3
```

---

### 10. Mean Shift
**Type**: Density-based mode-seeking

**How it works**: Finds modes (peaks) in density by shifting points toward density maxima.

**Pros**:
- ✅ Doesn't require k
- ✅ Finds arbitrary-shaped clusters
- ✅ Robust to outliers

**Cons**:
- ❌ Very slow (O(n²))
- ❌ Doesn't scale to large datasets
- ❌ Bandwidth parameter is critical

**Best for**: Small datasets, image segmentation, mode finding

**Parameters**:
- `bandwidth`: Kernel bandwidth (default: auto-estimated)

**Example**:
```bash
python main.py --algorithm=meanshift
```

---

### 11. Affinity Propagation (NEW)
**Type**: Graph-based message passing

**How it works**: Finds exemplars (representatives) by passing messages between data points.

**Pros**:
- ✅ Doesn't require k (automatically determines it)
- ✅ Produces exemplars for each cluster
- ✅ No assumptions about cluster shape

**Cons**:
- ❌ Very slow (O(n²))
- ❌ High memory usage
- ❌ Doesn't scale to large datasets

**Best for**: Small to medium datasets when cluster count is unknown

**Parameters**:
- `damping`: Damping factor (default: 0.5)
- `max_iter`: Maximum iterations (default: 200)

**Example**:
```bash
python main.py --algorithm=affinity_propagation
```

---

### 12. Autoencoder + K-Means (NEW - Deep Learning)
**Type**: Deep learning-based representation learning + centroid clustering

**How it works**: Trains an autoencoder neural network to learn compact representations of the data, then applies K-Means clustering in the learned latent space.

**Architecture**:
- Encoder: Input → [500, 500, 2000] → Latent (10-dim by default)
- Decoder: Latent → [2000, 500, 500] → Reconstructed output
- Two-stage process:
  1. Pretrain autoencoder with reconstruction loss
  2. Apply K-Means on learned latent representations

**Pros**:
- ✅ Learns non-linear feature representations
- ✅ Works well with high-dimensional data
- ✅ Can capture complex patterns
- ✅ Reduces dimensionality while preserving structure
- ✅ GPU acceleration available

**Cons**:
- ❌ Requires PyTorch installation
- ❌ Slower than traditional methods (training required)
- ❌ Requires hyperparameter tuning (epochs, learning rate, architecture)
- ❌ Not interpretable features

**Best for**: High-dimensional data where linear methods fail, complex non-linear patterns

**Parameters**:
- `n_clusters`: Number of clusters (default: 3)
- `encoding_dim`: Latent space dimension (default: 10)
- `pretrain_epochs`: Autoencoder training epochs (default: 100)
- `batch_size`: Training batch size (default: 256)
- `learning_rate`: Learning rate (default: 0.001)
- `device`: 'cuda' or 'cpu' (auto-detects GPU if available)

**Example**:
```bash
python main.py --algorithm=autoencoder_kmeans --n-clusters=5
# Or via Makefile
make run-autoencoder
```

---

### 13. DEC - Deep Embedded Clustering (NEW - Deep Learning)
**Type**: Deep learning-based joint representation learning and clustering

**How it works**: Jointly optimizes cluster assignments and feature representations through a deep neural network. Based on "Unsupervised Deep Embedding for Clustering Analysis" (Xie et al., 2016).

**Architecture**:
- Same autoencoder as above (encoder-decoder)
- Additional clustering layer with learnable cluster centers
- Three-stage process:
  1. Pretrain autoencoder with reconstruction loss
  2. Initialize cluster centers with K-Means
  3. Jointly optimize cluster assignments using KL divergence

**Clustering Mechanism**:
- Uses Student's t-distribution to compute soft cluster assignments
- Refines clusters by matching current distribution to target distribution
- Iteratively updates both representations and cluster centers

**Pros**:
- ✅ State-of-the-art deep clustering method
- ✅ Jointly learns features and clusters (better than two-stage)
- ✅ Can discover complex cluster structures
- ✅ Adapts representations specifically for clustering
- ✅ GPU acceleration available

**Cons**:
- ❌ Requires PyTorch installation
- ❌ Slowest algorithm (iterative optimization)
- ❌ Many hyperparameters to tune
- ❌ Can get stuck in local minima
- ❌ Requires good initialization

**Best for**: Complex datasets where traditional methods fail, when you want to learn task-specific representations

**Parameters**:
- `n_clusters`: Number of clusters (default: 3)
- `encoding_dim`: Latent space dimension (default: 10)
- `pretrain_epochs`: Autoencoder pretraining epochs (default: 100)
- `clustering_epochs`: Joint clustering epochs (default: 100)
- `batch_size`: Training batch size (default: 256)
- `learning_rate`: Learning rate (default: 0.001)
- `update_interval`: Target distribution update interval (default: 140)
- `tol`: Convergence tolerance (default: 0.001)
- `device`: 'cuda' or 'cpu' (auto-detects GPU if available)

**Example**:
```bash
python main.py --algorithm=dec --n-clusters=5
# Or via Makefile
make run-dec
```

---

## Algorithm Selection Guide

### Use K-Means when:
- ✅ You know the number of clusters
- ✅ Clusters are roughly spherical
- ✅ You have a large dataset
- ✅ Speed is important

### Use Mini-Batch K-Means when:
- ✅ K-Means works but dataset is very large (>10,000 samples)
- ✅ Speed is critical
- ✅ Slight accuracy trade-off is acceptable

### Use DBSCAN when:
- ✅ You don't know k
- ✅ Clusters have arbitrary shapes
- ✅ You need to detect outliers
- ✅ Density is relatively uniform

### Use OPTICS when:
- ✅ DBSCAN seems right but densities vary
- ✅ You want to analyze clustering at multiple scales
- ✅ You need a reachability plot

### Use HDBSCAN when:
- ✅ You have varying density clusters
- ✅ Robust outlier detection is needed
- ✅ You want hierarchical cluster relationships

### Use Hierarchical when:
- ✅ You want a dendrogram
- ✅ Nested cluster relationships matter
- ✅ Dataset is small to medium (<10,000 samples)

### Use BIRCH when:
- ✅ Dataset is very large
- ✅ Memory is limited
- ✅ Incremental clustering is needed
- ✅ Clusters are roughly spherical

### Use Gaussian Mixture when:
- ✅ You need soft clustering (probabilities)
- ✅ Clusters may overlap
- ✅ You want to model data distribution

### Use Spectral when:
- ✅ Clusters are non-convex
- ✅ Dataset is small
- ✅ Graph/network data

### Use Mean Shift when:
- ✅ Dataset is very small
- ✅ You don't know k
- ✅ Finding density modes is important

### Use Affinity Propagation when:
- ✅ You don't know k
- ✅ You need exemplar points
- ✅ Dataset is small (<1,000 samples)

### Use Autoencoder + K-Means when:
- ✅ Data is high-dimensional (many features)
- ✅ Linear methods (PCA + K-Means) don't work well
- ✅ You want to learn non-linear representations
- ✅ You have GPU available (optional but helps)
- ✅ You know the number of clusters

### Use DEC when:
- ✅ Traditional clustering methods fail
- ✅ You want state-of-the-art results
- ✅ You have complex, non-linear data
- ✅ You have GPU available (recommended)
- ✅ You're willing to tune hyperparameters
- ✅ You want features optimized specifically for clustering

## Performance Comparison

### Speed (fastest to slowest):
1. Mini-Batch K-Means ⚡⚡⚡⚡⚡
2. K-Means ⚡⚡⚡⚡
3. BIRCH ⚡⚡⚡⚡
4. DBSCAN ⚡⚡⚡
5. OPTICS ⚡⚡⚡
6. Gaussian Mixture ⚡⚡⚡
7. HDBSCAN ⚡⚡
8. Hierarchical ⚡⚡
9. Autoencoder + K-Means ⚡ (GPU: ⚡⚡)
10. Spectral ⚡
11. Mean Shift ⚡
12. Affinity Propagation ⚡
13. DEC 🐌 (GPU: ⚡)

### Scalability (best to worst):
1. Mini-Batch K-Means
2. K-Means
3. BIRCH
4. DBSCAN
5. OPTICS
6. Gaussian Mixture
7. Autoencoder + K-Means (with GPU)
8. HDBSCAN
9. DEC (with GPU)
10. Hierarchical
11. Spectral
12. Mean Shift
13. Affinity Propagation

### Handles Outliers (best to worst):
1. HDBSCAN ⭐⭐⭐⭐⭐
2. OPTICS ⭐⭐⭐⭐⭐
3. DBSCAN ⭐⭐⭐⭐
4. Mean Shift ⭐⭐⭐
5. Spectral ⭐⭐
6. Affinity Propagation ⭐⭐
7. Gaussian Mixture ⭐
8. BIRCH ⭐
9. Hierarchical ⭐
10. DEC ⭐ (depends on initialization)
11. Autoencoder + K-Means ❌
12. K-Means ❌
13. Mini-Batch K-Means ❌

## Running Multiple Algorithms

Compare all algorithms on your dataset:

```bash
make run-all
```

This will run all 13 algorithms (11 traditional + 2 deep learning) and save results to separate directories. Use MLflow to compare:

```bash
make mlflow-ui
# Open http://localhost:5000
```

## Tips for Algorithm Selection

1. **Start with K-Means**: It's fast and often works well
2. **Try DBSCAN/OPTICS**: If you suspect outliers or don't know k
3. **Use Mini-Batch K-Means**: For datasets >10,000 samples
4. **Try HDBSCAN**: For robust hierarchical density-based clustering
5. **Use BIRCH**: When memory is limited
6. **Try Deep Learning**: When traditional methods fail or for high-dimensional data
   - Start with **Autoencoder + K-Means** (simpler, faster)
   - Use **DEC** for state-of-the-art results (slower but better)
7. **Compare multiple**: Use `make run-all` and compare in MLflow

## References

### Traditional Methods
- [scikit-learn Clustering Documentation](https://scikit-learn.org/stable/modules/clustering.html)
- [HDBSCAN Documentation](https://hdbscan.readthedocs.io/)
- [Clustering Algorithms Comparison](https://scikit-learn.org/stable/auto_examples/cluster/plot_cluster_comparison.html)

### Deep Learning Methods
- [Deep Embedded Clustering (DEC)](https://arxiv.org/abs/1511.06335) - Xie et al., 2016
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
