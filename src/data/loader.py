"""Data loading module for tabular datasets."""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd


logger = logging.getLogger(__name__)


class DataLoader:
    """Load and validate tabular data from various sources."""

    def __init__(self, data_path: str):
        """
        Initialize the data loader.

        Args:
            data_path: Path to the data file
        """
        self.data_path = Path(data_path)
        self.df: Optional[pd.DataFrame] = None

    def load(self) -> pd.DataFrame:
        """
        Load data from file.

        Returns:
            Loaded DataFrame

        Raises:
            FileNotFoundError: If data file doesn't exist
            ValueError: If file format is not supported
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        logger.info(f"Loading data from {self.data_path}")

        # Determine file type and load accordingly
        if self.data_path.suffix == ".csv":
            self.df = pd.read_csv(self.data_path)
        elif self.data_path.suffix in [".xlsx", ".xls"]:
            self.df = pd.read_excel(self.data_path)
        elif self.data_path.suffix == ".parquet":
            self.df = pd.read_parquet(self.data_path)
        elif self.data_path.suffix == ".json":
            self.df = pd.read_json(self.data_path)
        else:
            raise ValueError(f"Unsupported file format: {self.data_path.suffix}")

        logger.info(f"Loaded data with shape {self.df.shape}")
        logger.info(f"Columns: {list(self.df.columns)}")

        return self.df

    def get_data(self) -> pd.DataFrame:
        """
        Get the loaded DataFrame.

        Returns:
            Loaded DataFrame

        Raises:
            ValueError: If data hasn't been loaded yet
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load() first.")
        return self.df

    def save(self, output_path: str, format: str = "csv") -> None:
        """
        Save the DataFrame to file.

        Args:
            output_path: Path to save the file
            format: Output format (csv, parquet, excel)
        """
        if self.df is None:
            raise ValueError("No data to save. Load data first.")

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving data to {output_file}")

        if format == "csv":
            self.df.to_csv(output_file, index=False)
        elif format == "parquet":
            self.df.to_parquet(output_file, index=False)
        elif format == "excel":
            self.df.to_excel(output_file, index=False)
        else:
            raise ValueError(f"Unsupported output format: {format}")

        logger.info(f"Data saved successfully")
