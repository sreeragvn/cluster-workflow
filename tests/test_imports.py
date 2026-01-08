"""Test that all core modules can be imported successfully."""

import pytest


def test_data_loader_import() -> None:
    """Test DataLoader import."""
    from src.data.loader import DataLoader

    assert DataLoader is not None


def test_data_investigator_import() -> None:
    """Test DataInvestigator import."""
    from src.data.investigation import DataInvestigator

    assert DataInvestigator is not None


def test_data_preprocessor_import() -> None:
    """Test DataPreprocessor import."""
    from src.data.preprocessing import DataPreprocessor

    assert DataPreprocessor is not None


def test_feature_engineer_import() -> None:
    """Test FeatureEngineer import."""
    from src.features.engineering import FeatureEngineer

    assert FeatureEngineer is not None


def test_clustering_models_import() -> None:
    """Test clustering model imports."""
    from src.models.clustering import (
        ClusteringModel,
        KMeansClustering,
        DBSCANClustering,
        HierarchicalClustering,
        GaussianMixtureClustering,
        HDBSCANClustering,
        MeanShiftClustering,
        SpectralClusteringModel,
        create_clustering_model,
    )

    assert ClusteringModel is not None
    assert KMeansClustering is not None
    assert DBSCANClustering is not None
    assert HierarchicalClustering is not None
    assert GaussianMixtureClustering is not None
    assert HDBSCANClustering is not None
    assert MeanShiftClustering is not None
    assert SpectralClusteringModel is not None
    assert create_clustering_model is not None


def test_evaluation_import() -> None:
    """Test evaluation module imports."""
    from src.models.evaluation import ClusteringEvaluator, find_optimal_k

    assert ClusteringEvaluator is not None
    assert find_optimal_k is not None


def test_visualization_import() -> None:
    """Test ClusterVisualizer import."""
    from src.visualization.plots import ClusterVisualizer

    assert ClusterVisualizer is not None


def test_utils_import() -> None:
    """Test utility module imports."""
    from src.utils.logger import setup_logger, get_console
    from src.utils.config import config_to_dict, save_config

    assert setup_logger is not None
    assert get_console is not None
    assert config_to_dict is not None
    assert save_config is not None


def test_all_imports() -> None:
    """Test all core imports together."""
    from src.data.loader import DataLoader
    from src.data.investigation import DataInvestigator
    from src.data.preprocessing import DataPreprocessor
    from src.features.engineering import FeatureEngineer
    from src.models.clustering import create_clustering_model
    from src.models.evaluation import ClusteringEvaluator
    from src.visualization.plots import ClusterVisualizer
    from src.utils.logger import setup_logger
    from src.utils.config import config_to_dict

    # All imports successful
    assert True
