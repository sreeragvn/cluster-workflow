"""Test data preprocessing functionality."""

import pandas as pd
import numpy as np
import pytest
from src.data.preprocessing import DataPreprocessor


def test_preprocessor_initialization(sample_data: pd.DataFrame) -> None:
    """Test DataPreprocessor initialization."""
    preprocessor = DataPreprocessor(sample_data)
    assert preprocessor.df is not None
    assert len(preprocessor.df) == len(sample_data)


def test_handle_missing_values(data_with_missing: pd.DataFrame) -> None:
    """Test handling missing values."""
    preprocessor = DataPreprocessor(data_with_missing)

    # Mean imputation
    result = preprocessor.handle_missing_values(
        numerical_strategy="mean", categorical_strategy="most_frequent"
    )

    assert result.isna().sum().sum() == 0


def test_encode_categorical(sample_data: pd.DataFrame) -> None:
    """Test categorical encoding."""
    preprocessor = DataPreprocessor(sample_data)

    # One-hot encoding
    result = preprocessor.encode_categorical(encoding_type="onehot")

    # Should have more columns after one-hot encoding
    assert len(result.columns) > len(sample_data.columns)

    # Original categorical column should be removed
    assert "category" not in result.columns


def test_scale_features(numerical_data: pd.DataFrame) -> None:
    """Test feature scaling."""
    preprocessor = DataPreprocessor(numerical_data)

    # Standard scaling
    result = preprocessor.scale_features(method="standard")

    # Check that values are scaled (mean ~0, std ~1)
    for col in result.columns:
        assert abs(result[col].mean()) < 0.1
        assert abs(result[col].std() - 1.0) < 0.1


def test_remove_outliers(sample_data: pd.DataFrame) -> None:
    """Test outlier removal."""
    preprocessor = DataPreprocessor(sample_data)

    original_len = len(preprocessor.df)
    result = preprocessor.remove_outliers(method="iqr", threshold=1.5)

    # Some rows should be removed (or same if no outliers)
    assert len(result) <= original_len


def test_remove_correlated_features(correlated_data: pd.DataFrame) -> None:
    """Test correlated feature removal."""
    preprocessor = DataPreprocessor(correlated_data)

    # Remove highly correlated features
    result = preprocessor.remove_correlated_features(threshold=0.9, method="pearson")

    # Should have fewer features
    assert len(result.columns) < len(correlated_data.columns)

    # feature3 should remain (independent)
    assert "feature3" in result.columns


def test_preprocess_pipeline(sample_data: pd.DataFrame) -> None:
    """Test complete preprocessing pipeline."""
    preprocessor = DataPreprocessor(sample_data)

    result = preprocessor.preprocess_pipeline(
        handle_missing=True,
        remove_outliers=False,
        encode_categorical=True,
        scale_features=True,
        remove_low_variance=False,
        remove_correlated=False,
        numerical_strategy="mean",
        categorical_strategy="most_frequent",
        encoding_type="onehot",
        scaling_method="standard",
    )

    assert isinstance(result, pd.DataFrame)
    assert len(result) > 0
    assert len(result.columns) > 0

    # No missing values
    assert result.isna().sum().sum() == 0

    # All numeric after encoding
    assert all(result.dtypes != "object")


def test_preprocess_pipeline_with_correlation_removal(sample_data: pd.DataFrame) -> None:
    """Test preprocessing pipeline with correlation removal."""
    # Add correlated feature
    sample_data["correlated_feature"] = sample_data["feature1"] * 1.01

    preprocessor = DataPreprocessor(sample_data)

    result = preprocessor.preprocess_pipeline(
        handle_missing=False,
        remove_outliers=False,
        encode_categorical=True,
        scale_features=True,
        remove_low_variance=False,
        remove_correlated=True,
        encoding_type="onehot",
        scaling_method="standard",
        correlation_threshold=0.9,
    )

    assert isinstance(result, pd.DataFrame)
    assert len(result.columns) >= 3  # At least original features remain


def test_numerical_data_preprocessing(numerical_data: pd.DataFrame) -> None:
    """Test preprocessing numerical-only data."""
    preprocessor = DataPreprocessor(numerical_data)

    result = preprocessor.preprocess_pipeline(
        handle_missing=False,
        remove_outliers=True,
        encode_categorical=False,
        scale_features=True,
        scaling_method="minmax",
    )

    assert isinstance(result, pd.DataFrame)

    # MinMax scaling: values should be in [0, 1]
    for col in result.columns:
        assert result[col].min() >= 0
        assert result[col].max() <= 1
