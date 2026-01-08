"""Integration tests for the complete workflow."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from src.data.loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.models.clustering import create_clustering_model
from src.models.evaluation import ClusteringEvaluator


def test_end_to_end_workflow(crime_data_path: str) -> None:
    """Test complete workflow from loading to evaluation."""
    # 1. Load data
    loader = DataLoader(crime_data_path)
    raw_data = loader.load()
    assert len(raw_data) == 50

    # 2. Preprocess data
    preprocessor = DataPreprocessor(raw_data)
    processed_data = preprocessor.preprocess_pipeline(
        handle_missing=True,
        remove_outliers=False,
        encode_categorical=True,
        scale_features=True,
        remove_low_variance=False,
        remove_correlated=False,
        encoding_type="onehot",
        scaling_method="standard",
    )
    assert len(processed_data) > 0
    assert processed_data.isna().sum().sum() == 0

    # 3. Cluster data
    X = processed_data.values
    model = create_clustering_model("kmeans", n_clusters=3, random_state=42)
    labels = model.fit(X)
    assert len(labels) == len(X)
    assert len(set(labels)) == 3

    # 4. Evaluate clustering
    evaluator = ClusteringEvaluator(X, labels)
    metrics = evaluator.evaluate_all(model.get_cluster_centers())

    assert "silhouette_score" in metrics
    assert "davies_bouldin_index" in metrics
    assert "calinski_harabasz_score" in metrics
    assert metrics["n_clusters"] == 3


def test_workflow_with_different_algorithms(crime_data_path: str) -> None:
    """Test workflow with multiple algorithms."""
    # Load and preprocess
    loader = DataLoader(crime_data_path)
    raw_data = loader.load()

    preprocessor = DataPreprocessor(raw_data)
    processed_data = preprocessor.preprocess_pipeline(
        handle_missing=True,
        encode_categorical=True,
        scale_features=True,
        encoding_type="onehot",
        scaling_method="standard",
    )

    X = processed_data.values

    # Test multiple algorithms
    algorithms = [
        ("kmeans", {"n_clusters": 3, "random_state": 42}),
        ("dbscan", {"eps": 2.0, "min_samples": 3}),
        ("hierarchical", {"n_clusters": 3, "metric": "euclidean"}),
    ]

    for algo_name, params in algorithms:
        model = create_clustering_model(algo_name, **params)
        labels = model.fit(X)

        assert len(labels) == len(X)
        assert len(set(labels)) >= 1  # At least one cluster


def test_workflow_with_correlation_removal(crime_data_path: str) -> None:
    """Test workflow with correlation-based feature removal."""
    # Load data
    loader = DataLoader(crime_data_path)
    raw_data = loader.load()

    # Preprocess with correlation removal
    preprocessor = DataPreprocessor(raw_data)
    processed_data = preprocessor.preprocess_pipeline(
        handle_missing=True,
        encode_categorical=True,
        scale_features=True,
        remove_correlated=True,
        encoding_type="onehot",
        scaling_method="standard",
        correlation_threshold=0.9,
    )

    assert len(processed_data) > 0

    # Cluster
    X = processed_data.values
    model = create_clustering_model("kmeans", n_clusters=3, random_state=42)
    labels = model.fit(X)

    assert len(labels) == len(X)
    assert len(set(labels)) == 3


def test_workflow_pipeline_consistency(numerical_data: pd.DataFrame) -> None:
    """Test that preprocessing pipeline produces consistent results."""
    preprocessor1 = DataPreprocessor(numerical_data.copy())
    result1 = preprocessor1.preprocess_pipeline(
        handle_missing=False,
        encode_categorical=False,
        scale_features=True,
        scaling_method="standard",
    )

    preprocessor2 = DataPreprocessor(numerical_data.copy())
    result2 = preprocessor2.preprocess_pipeline(
        handle_missing=False,
        encode_categorical=False,
        scale_features=True,
        scaling_method="standard",
    )

    # Results should be identical
    pd.testing.assert_frame_equal(result1, result2)


def test_clustering_reproducibility(numerical_data: pd.DataFrame) -> None:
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
