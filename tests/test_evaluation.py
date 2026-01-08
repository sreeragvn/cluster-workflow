"""Test clustering evaluation metrics."""

import numpy as np
import pytest
from src.models.evaluation import ClusteringEvaluator, find_optimal_k


@pytest.fixture
def labeled_clustering_data() -> tuple[np.ndarray, np.ndarray]:
    """Create sample data with labels for evaluation."""
    np.random.seed(42)
    # Create 3 clear clusters
    cluster1 = np.random.randn(30, 2) + [0, 0]
    cluster2 = np.random.randn(30, 2) + [5, 5]
    cluster3 = np.random.randn(30, 2) + [10, 0]

    X = np.vstack([cluster1, cluster2, cluster3])
    labels = np.array([0] * 30 + [1] * 30 + [2] * 30)

    return X, labels


def test_evaluator_initialization(labeled_clustering_data: tuple) -> None:
    """Test ClusteringEvaluator initialization."""
    X, labels = labeled_clustering_data
    evaluator = ClusteringEvaluator(X, labels)

    assert evaluator.X is not None
    assert evaluator.labels is not None
    assert len(evaluator.X) == len(evaluator.labels)


def test_silhouette_score(labeled_clustering_data: tuple) -> None:
    """Test silhouette score calculation."""
    X, labels = labeled_clustering_data
    evaluator = ClusteringEvaluator(X, labels)

    score = evaluator.silhouette_coefficient()

    assert isinstance(score, float)
    assert -1 <= score <= 1
    # With clear clusters, should have good score
    assert score > 0.5


def test_davies_bouldin_index(labeled_clustering_data: tuple) -> None:
    """Test Davies-Bouldin index calculation."""
    X, labels = labeled_clustering_data
    evaluator = ClusteringEvaluator(X, labels)

    score = evaluator.davies_bouldin_index()

    assert isinstance(score, float)
    assert score >= 0
    # With clear clusters, should have low score
    assert score < 1.0


def test_calinski_harabasz_score(labeled_clustering_data: tuple) -> None:
    """Test Calinski-Harabasz score calculation."""
    X, labels = labeled_clustering_data
    evaluator = ClusteringEvaluator(X, labels)

    score = evaluator.calinski_harabasz_score_()

    assert isinstance(score, float)
    assert score > 0
    # With clear clusters, should have high score
    assert score > 100


def test_cluster_sizes(labeled_clustering_data: tuple) -> None:
    """Test cluster size calculation."""
    X, labels = labeled_clustering_data
    evaluator = ClusteringEvaluator(X, labels)

    sizes = evaluator.cluster_sizes()

    assert isinstance(sizes, dict)
    assert len(sizes) == 3
    assert all(size == 30 for size in sizes.values())


def test_inertia(labeled_clustering_data: tuple) -> None:
    """Test inertia calculation with cluster centers."""
    X, labels = labeled_clustering_data
    evaluator = ClusteringEvaluator(X, labels)

    # Calculate cluster centers manually
    centers = np.array(
        [X[labels == i].mean(axis=0) for i in range(len(set(labels)))]
    )

    inertia = evaluator.inertia(centers)

    assert isinstance(inertia, float)
    assert inertia > 0


def test_silhouette_samples_scores(labeled_clustering_data: tuple) -> None:
    """Test silhouette sample scores calculation."""
    X, labels = labeled_clustering_data
    evaluator = ClusteringEvaluator(X, labels)

    samples = evaluator.silhouette_samples_scores()

    assert isinstance(samples, np.ndarray)
    assert len(samples) == len(X)
    assert all(-1 <= s <= 1 for s in samples)


def test_evaluate_all(labeled_clustering_data: tuple) -> None:
    """Test evaluate_all method."""
    X, labels = labeled_clustering_data
    evaluator = ClusteringEvaluator(X, labels)

    # Calculate cluster centers
    centers = np.array(
        [X[labels == i].mean(axis=0) for i in range(len(set(labels)))]
    )

    metrics = evaluator.evaluate_all(centers)

    assert isinstance(metrics, dict)
    assert "silhouette_score" in metrics
    assert "davies_bouldin_index" in metrics
    assert "calinski_harabasz_score" in metrics
    assert "n_clusters" in metrics
    assert "inertia" in metrics

    # Check metric ranges
    assert -1 <= metrics["silhouette_score"] <= 1
    assert metrics["davies_bouldin_index"] >= 0
    assert metrics["calinski_harabasz_score"] > 0
    assert metrics["n_clusters"] == 3
    assert metrics["inertia"] > 0


def test_find_optimal_k(labeled_clustering_data: tuple) -> None:
    """Test find_optimal_k function."""
    X, _ = labeled_clustering_data

    # Test with silhouette method
    optimal_k = find_optimal_k(X, range(2, 6), method="silhouette")

    assert isinstance(optimal_k, int)
    assert 2 <= optimal_k <= 5
    # With 3 clear clusters, should find k=3
    assert optimal_k == 3


def test_find_optimal_k_inertia(labeled_clustering_data: tuple) -> None:
    """Test find_optimal_k with inertia method."""
    X, _ = labeled_clustering_data

    optimal_k = find_optimal_k(X, range(2, 6), method="inertia")

    assert isinstance(optimal_k, int)
    assert 2 <= optimal_k <= 5


def test_find_optimal_k_calinski_harabasz(labeled_clustering_data: tuple) -> None:
    """Test find_optimal_k with Calinski-Harabasz method."""
    X, _ = labeled_clustering_data

    optimal_k = find_optimal_k(X, range(2, 6), method="calinski_harabasz")

    assert isinstance(optimal_k, int)
    assert 2 <= optimal_k <= 5


def test_evaluation_with_noise_labels() -> None:
    """Test evaluation with noise labels (e.g., from DBSCAN)."""
    np.random.seed(42)
    X = np.random.randn(50, 2)
    labels = np.array([0] * 20 + [1] * 20 + [-1] * 10)  # -1 for noise

    evaluator = ClusteringEvaluator(X, labels)

    # Should handle noise labels
    score = evaluator.silhouette_coefficient()
    assert isinstance(score, float)

    sizes = evaluator.cluster_sizes()
    assert -1 in sizes  # Noise points counted
    assert sizes[-1] == 10
