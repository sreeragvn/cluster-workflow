"""Test clustering algorithms."""

import numpy as np
import pytest
from src.models.clustering import (
    create_clustering_model,
    KMeansClustering,
    DBSCANClustering,
    HierarchicalClustering,
    GaussianMixtureClustering,
    HDBSCANClustering,
    MeanShiftClustering,
    SpectralClusteringModel,
)


@pytest.fixture
def clustering_data() -> np.ndarray:
    """Create sample data for clustering."""
    np.random.seed(42)
    # Create 3 clear clusters
    cluster1 = np.random.randn(30, 2) + [0, 0]
    cluster2 = np.random.randn(30, 2) + [5, 5]
    cluster3 = np.random.randn(30, 2) + [10, 0]
    return np.vstack([cluster1, cluster2, cluster3])


def test_kmeans_clustering(clustering_data: np.ndarray) -> None:
    """Test K-Means clustering."""
    model = KMeansClustering(n_clusters=3, random_state=42)
    labels = model.fit(clustering_data)

    assert len(labels) == len(clustering_data)
    assert len(set(labels)) == 3
    assert all(label >= 0 for label in labels)


def test_kmeans_cluster_centers(clustering_data: np.ndarray) -> None:
    """Test K-Means cluster centers."""
    model = KMeansClustering(n_clusters=3, random_state=42)
    model.fit(clustering_data)

    centers = model.get_cluster_centers()
    assert centers is not None
    assert centers.shape == (3, clustering_data.shape[1])


def test_dbscan_clustering(clustering_data: np.ndarray) -> None:
    """Test DBSCAN clustering."""
    model = DBSCANClustering(eps=1.5, min_samples=5)
    labels = model.fit(clustering_data)

    assert len(labels) == len(clustering_data)
    # DBSCAN may find different number of clusters or noise points (-1)
    assert len(set(labels)) >= 1


def test_hierarchical_clustering(clustering_data: np.ndarray) -> None:
    """Test Hierarchical clustering."""
    model = HierarchicalClustering(n_clusters=3, linkage="ward", metric="euclidean")
    labels = model.fit(clustering_data)

    assert len(labels) == len(clustering_data)
    assert len(set(labels)) == 3
    assert all(label >= 0 for label in labels)


def test_gaussian_mixture_clustering(clustering_data: np.ndarray) -> None:
    """Test Gaussian Mixture clustering."""
    model = GaussianMixtureClustering(n_components=3, random_state=42)
    labels = model.fit(clustering_data)

    assert len(labels) == len(clustering_data)
    assert len(set(labels)) == 3
    assert all(label >= 0 for label in labels)


def test_hdbscan_clustering(clustering_data: np.ndarray) -> None:
    """Test HDBSCAN clustering."""
    model = HDBSCANClustering(min_cluster_size=10, min_samples=5)
    labels = model.fit(clustering_data)

    assert len(labels) == len(clustering_data)
    # HDBSCAN may find noise points (-1)
    assert len(set(labels)) >= 1


def test_meanshift_clustering(clustering_data: np.ndarray) -> None:
    """Test Mean Shift clustering."""
    model = MeanShiftClustering()
    labels = model.fit(clustering_data)

    assert len(labels) == len(clustering_data)
    assert len(set(labels)) >= 1
    assert all(label >= 0 for label in labels)


def test_spectral_clustering(clustering_data: np.ndarray) -> None:
    """Test Spectral clustering."""
    model = SpectralClusteringModel(n_clusters=3, random_state=42)
    labels = model.fit(clustering_data)

    assert len(labels) == len(clustering_data)
    assert len(set(labels)) == 3
    assert all(label >= 0 for label in labels)


def test_create_clustering_model_kmeans() -> None:
    """Test factory function with K-Means."""
    model = create_clustering_model("kmeans", n_clusters=3, random_state=42)
    assert isinstance(model, KMeansClustering)


def test_create_clustering_model_dbscan() -> None:
    """Test factory function with DBSCAN."""
    model = create_clustering_model("dbscan", eps=0.5, min_samples=5)
    assert isinstance(model, DBSCANClustering)


def test_create_clustering_model_hierarchical() -> None:
    """Test factory function with Hierarchical."""
    model = create_clustering_model("hierarchical", n_clusters=3)
    assert isinstance(model, HierarchicalClustering)


def test_create_clustering_model_gaussian_mixture() -> None:
    """Test factory function with Gaussian Mixture."""
    model = create_clustering_model("gaussian_mixture", n_components=3)
    assert isinstance(model, GaussianMixtureClustering)


def test_create_clustering_model_hdbscan() -> None:
    """Test factory function with HDBSCAN."""
    model = create_clustering_model("hdbscan", min_cluster_size=5)
    assert isinstance(model, HDBSCANClustering)


def test_create_clustering_model_meanshift() -> None:
    """Test factory function with Mean Shift."""
    model = create_clustering_model("meanshift")
    assert isinstance(model, MeanShiftClustering)


def test_create_clustering_model_spectral() -> None:
    """Test factory function with Spectral."""
    model = create_clustering_model("spectral", n_clusters=3)
    assert isinstance(model, SpectralClusteringModel)


def test_create_clustering_model_invalid() -> None:
    """Test factory function with invalid algorithm."""
    with pytest.raises(ValueError):
        create_clustering_model("invalid_algorithm")


def test_clustering_with_crime_data(crime_data) -> None:
    """Test clustering on real crime data."""
    # Prepare numerical data only
    numerical_cols = crime_data.select_dtypes(include=[np.number]).columns
    X = crime_data[numerical_cols].values

    # Test K-Means
    kmeans = create_clustering_model("kmeans", n_clusters=3, random_state=42)
    labels = kmeans.fit(X)

    assert len(labels) == len(X)
    assert len(set(labels)) == 3

    # Test DBSCAN
    dbscan = create_clustering_model("dbscan", eps=2.0, min_samples=3)
    labels = dbscan.fit(X)

    assert len(labels) == len(X)
    assert len(set(labels)) >= 1
