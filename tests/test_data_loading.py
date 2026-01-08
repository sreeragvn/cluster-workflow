"""Test data loading functionality."""

import pandas as pd
import pytest
from pathlib import Path
from src.data.loader import DataLoader


def test_load_csv(crime_data_path: str) -> None:
    """Test loading CSV file."""
    loader = DataLoader(crime_data_path)
    df = loader.load()

    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert len(df.columns) > 0


def test_load_nonexistent_file() -> None:
    """Test loading nonexistent file raises error."""
    with pytest.raises(FileNotFoundError):
        loader = DataLoader("nonexistent_file.csv")
        loader.load()


def test_dataloader_initialization(crime_data_path: str) -> None:
    """Test DataLoader initialization."""
    loader = DataLoader(crime_data_path)
    assert str(loader.data_path) == crime_data_path
    assert loader.data_path.exists()


def test_crime_data_structure(crime_data: pd.DataFrame) -> None:
    """Test crime data has expected structure."""
    assert len(crime_data) == 50
    assert len(crime_data.columns) == 6

    # Check for expected columns
    expected_cols = ["Murder", "Assault", "UrbanPop", "Rape"]
    for col in expected_cols:
        assert col in crime_data.columns
