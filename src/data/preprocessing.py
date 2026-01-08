"""Data preprocessing module for cleaning and transforming data."""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler


logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocess data for clustering."""

    def __init__(self, df: pd.DataFrame):
        """
        Initialize the preprocessor.

        Args:
            df: Input DataFrame
        """
        self.df = df.copy()
        self.original_df = df.copy()
        self.numerical_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler: Optional[StandardScaler] = None
        self._identify_column_types()

    def _identify_column_types(self) -> None:
        """Identify numerical and categorical columns."""
        for col in self.df.columns:
            if pd.api.types.is_numeric_dtype(self.df[col]):
                self.numerical_cols.append(col)
            else:
                self.categorical_cols.append(col)

        logger.info(f"Numerical columns: {self.numerical_cols}")
        logger.info(f"Categorical columns: {self.categorical_cols}")

    def handle_missing_values(
        self, numerical_strategy: str = "mean", categorical_strategy: str = "most_frequent"
    ) -> pd.DataFrame:
        """
        Handle missing values in the dataset.

        Args:
            numerical_strategy: Strategy for numerical columns ('mean', 'median', 'most_frequent')
            categorical_strategy: Strategy for categorical columns ('most_frequent', 'constant')

        Returns:
            DataFrame with missing values handled
        """
        logger.info("Handling missing values")

        # Handle numerical columns
        if self.numerical_cols:
            num_imputer = SimpleImputer(strategy=numerical_strategy)
            self.df[self.numerical_cols] = num_imputer.fit_transform(self.df[self.numerical_cols])
            logger.info(f"Imputed numerical columns with {numerical_strategy} strategy")

        # Handle categorical columns
        if self.categorical_cols:
            cat_imputer = SimpleImputer(strategy=categorical_strategy)
            self.df[self.categorical_cols] = cat_imputer.fit_transform(
                self.df[self.categorical_cols]
            )
            logger.info(f"Imputed categorical columns with {categorical_strategy} strategy")

        return self.df

    def remove_outliers(
        self, method: str = "iqr", threshold: float = 1.5, columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Remove outliers from the dataset.

        Args:
            method: Method to use ('iqr' or 'zscore')
            threshold: Threshold for outlier detection
            columns: Columns to check for outliers (default: all numerical columns)

        Returns:
            DataFrame with outliers removed
        """
        logger.info(f"Removing outliers using {method} method")

        if columns is None:
            columns = self.numerical_cols

        initial_rows = len(self.df)
        mask = pd.Series([True] * len(self.df))

        for col in columns:
            if col not in self.numerical_cols:
                logger.warning(f"Skipping non-numerical column: {col}")
                continue

            if method == "iqr":
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                col_mask = (self.df[col] >= lower_bound) & (self.df[col] <= upper_bound)
            elif method == "zscore":
                from scipy import stats

                z_scores = np.abs(stats.zscore(self.df[col]))
                col_mask = z_scores <= threshold
            else:
                raise ValueError(f"Unknown method: {method}")

            mask &= col_mask

        self.df = self.df[mask].reset_index(drop=True)
        removed_rows = initial_rows - len(self.df)
        logger.info(f"Removed {removed_rows} rows ({removed_rows/initial_rows*100:.2f}%)")

        return self.df

    def encode_categorical(
        self, encoding_type: str = "label", drop_first: bool = True
    ) -> pd.DataFrame:
        """
        Encode categorical variables.

        Args:
            encoding_type: Type of encoding ('label' or 'onehot')
            drop_first: Whether to drop first dummy variable (for onehot encoding)

        Returns:
            DataFrame with encoded categorical variables
        """
        logger.info(f"Encoding categorical variables using {encoding_type} encoding")

        if not self.categorical_cols:
            logger.info("No categorical columns to encode")
            return self.df

        if encoding_type == "label":
            for col in self.categorical_cols:
                le = LabelEncoder()
                self.df[col] = le.fit_transform(self.df[col].astype(str))
                self.label_encoders[col] = le
                logger.info(f"Label encoded column: {col}")

        elif encoding_type == "onehot":
            self.df = pd.get_dummies(
                self.df, columns=self.categorical_cols, drop_first=drop_first, dtype=float
            )
            logger.info(f"One-hot encoded {len(self.categorical_cols)} categorical columns")
            # Update column lists after one-hot encoding
            self.numerical_cols = [col for col in self.df.columns]
            self.categorical_cols = []

        else:
            raise ValueError(f"Unknown encoding type: {encoding_type}")

        return self.df

    def scale_features(
        self, method: str = "standard", columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Scale numerical features.

        Args:
            method: Scaling method ('standard' or 'minmax')
            columns: Columns to scale (default: all numerical columns)

        Returns:
            DataFrame with scaled features
        """
        logger.info(f"Scaling features using {method} scaling")

        if columns is None:
            columns = self.numerical_cols

        if not columns:
            logger.warning("No columns to scale")
            return self.df

        if method == "standard":
            self.scaler = StandardScaler()
        elif method == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")

        self.df[columns] = self.scaler.fit_transform(self.df[columns])
        logger.info(f"Scaled {len(columns)} columns")

        return self.df

    def remove_low_variance_features(self, threshold: float = 0.01) -> pd.DataFrame:
        """
        Remove features with low variance.

        Args:
            threshold: Variance threshold

        Returns:
            DataFrame with low variance features removed
        """
        logger.info(f"Removing features with variance < {threshold}")

        initial_cols = len(self.df.columns)
        variances = self.df[self.numerical_cols].var()
        low_var_cols = variances[variances < threshold].index.tolist()

        if low_var_cols:
            self.df = self.df.drop(columns=low_var_cols)
            self.numerical_cols = [col for col in self.numerical_cols if col not in low_var_cols]
            logger.info(f"Removed {len(low_var_cols)} low variance features: {low_var_cols}")
        else:
            logger.info("No low variance features found")

        return self.df

    def remove_correlated_features(
        self, threshold: float = 0.9, method: str = "pearson"
    ) -> pd.DataFrame:
        """
        Remove highly correlated features to avoid redundancy.

        Args:
            threshold: Correlation threshold (features with |correlation| > threshold are flagged)
            method: Correlation method ('pearson', 'spearman', 'kendall')

        Returns:
            DataFrame with highly correlated features removed
        """
        from rich.table import Table
        from src.utils.logger import get_console

        console = get_console()
        logger.info(f"Removing features with correlation > {threshold} using {method} method")

        if len(self.numerical_cols) < 2:
            logger.info("Need at least 2 numerical columns for correlation removal")
            return self.df

        # Compute correlation matrix
        corr_matrix = self.df[self.numerical_cols].corr(method=method).abs()

        # Find features to remove
        upper_tri = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )

        to_drop = []
        dropped_pairs = []

        for column in upper_tri.columns:
            if column in to_drop:
                continue

            # Find correlated features
            correlated_features = upper_tri[column][upper_tri[column] > threshold]

            for corr_feature in correlated_features.index:
                if corr_feature not in to_drop:
                    to_drop.append(corr_feature)
                    dropped_pairs.append(
                        (column, corr_feature, corr_matrix.loc[column, corr_feature])
                    )

        if to_drop:
            # Display removed features with Rich table
            table = Table(
                title=f"Removed Correlated Features (|r| > {threshold})",
                show_header=True,
                header_style="bold yellow"
            )
            table.add_column("Kept Feature", style="green")
            table.add_column("Removed Feature", style="red")
            table.add_column("Correlation", style="yellow", justify="right")

            for kept, removed, corr_val in dropped_pairs:
                table.add_row(kept, removed, f"{corr_val:.3f}")

            console.print(table)

            # Remove features
            self.df = self.df.drop(columns=to_drop)
            self.numerical_cols = [col for col in self.numerical_cols if col not in to_drop]

            logger.info(f"Removed {len(to_drop)} correlated features: {to_drop}")
        else:
            console.print(f"[green]✓[/green] No highly correlated features to remove (threshold={threshold})")

        return self.df

    def get_processed_data(self) -> pd.DataFrame:
        """
        Get the processed DataFrame.

        Returns:
            Processed DataFrame
        """
        return self.df

    def get_feature_names(self) -> List[str]:
        """
        Get the list of feature names after preprocessing.

        Returns:
            List of feature names
        """
        return list(self.df.columns)

    def preprocess_pipeline(
        self,
        handle_missing: bool = True,
        remove_outliers: bool = False,
        encode_categorical: bool = True,
        scale_features: bool = True,
        remove_low_variance: bool = False,
        remove_correlated: bool = False,
        **kwargs: Dict,
    ) -> pd.DataFrame:
        """
        Run the full preprocessing pipeline.

        Args:
            handle_missing: Whether to handle missing values
            remove_outliers: Whether to remove outliers
            encode_categorical: Whether to encode categorical variables
            scale_features: Whether to scale features
            remove_low_variance: Whether to remove low variance features
            remove_correlated: Whether to remove highly correlated features
            **kwargs: Additional arguments for specific preprocessing steps

        Returns:
            Fully preprocessed DataFrame
        """
        logger.info("Running preprocessing pipeline")

        if handle_missing:
            self.handle_missing_values(
                numerical_strategy=kwargs.get("numerical_strategy", "mean"),
                categorical_strategy=kwargs.get("categorical_strategy", "most_frequent"),
            )

        if remove_outliers:
            self.remove_outliers(
                method=kwargs.get("outlier_method", "iqr"),
                threshold=kwargs.get("outlier_threshold", 1.5),
            )

        if encode_categorical:
            self.encode_categorical(
                encoding_type=kwargs.get("encoding_type", "label"),
                drop_first=kwargs.get("drop_first", True),
            )

        if remove_low_variance:
            self.remove_low_variance_features(
                threshold=kwargs.get("variance_threshold", 0.01)
            )

        if remove_correlated:
            self.remove_correlated_features(
                threshold=kwargs.get("correlation_threshold", 0.9),
                method=kwargs.get("correlation_method", "pearson"),
            )

        if scale_features:
            self.scale_features(method=kwargs.get("scaling_method", "standard"))

        logger.info(f"Preprocessing complete. Final shape: {self.df.shape}")

        return self.df
