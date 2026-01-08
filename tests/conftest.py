"""Pytest configuration and shared fixtures."""

import pandas as pd
import numpy as np
import pytest
from pathlib import Path


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create sample data for testing."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "feature1": np.random.randn(100),
            "feature2": np.random.randn(100),
            "feature3": np.random.randn(100),
            "category": np.random.choice(["A", "B", "C"], 100),
        }
    )


@pytest.fixture
def crime_data_path() -> str:
    """Path to crime dataset."""
    return "data/raw/crime_data.csv"


@pytest.fixture
def crime_data(crime_data_path: str) -> pd.DataFrame:
    """Load crime dataset if available."""
    path = Path(crime_data_path)
    if path.exists():
        return pd.read_csv(crime_data_path)
    pytest.skip(f"Crime data not found at {crime_data_path}")


@pytest.fixture
def numerical_data() -> pd.DataFrame:
    """Create numerical-only sample data."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "x": np.random.randn(50),
            "y": np.random.randn(50),
            "z": np.random.randn(50),
        }
    )


@pytest.fixture
def data_with_missing() -> pd.DataFrame:
    """Create data with missing values."""
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "a": np.random.randn(50),
            "b": np.random.randn(50),
            "c": np.random.randn(50),
        }
    )
    # Introduce missing values
    df.loc[0:5, "a"] = np.nan
    df.loc[10:15, "b"] = np.nan
    return df


@pytest.fixture
def correlated_data() -> pd.DataFrame:
    """Create data with highly correlated features."""
    np.random.seed(42)
    x = np.random.randn(100)
    return pd.DataFrame(
        {
            "feature1": x,
            "feature2": x + np.random.randn(100) * 0.1,  # High correlation
            "feature3": np.random.randn(100),  # Independent
        }
    )
