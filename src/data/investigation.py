"""Data investigation and exploratory data analysis module."""

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rich.panel import Panel
from rich.table import Table
from scipy import stats

from src.utils.logger import get_console


logger = logging.getLogger(__name__)
console = get_console()


class DataInvestigator:
    """Investigate and analyze data properties."""

    def __init__(self, df: pd.DataFrame):
        """
        Initialize the data investigator.

        Args:
            df: Input DataFrame
        """
        self.df = df
        self.numerical_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self._identify_column_types()

    def _identify_column_types(self) -> None:
        """Identify numerical and categorical columns."""
        for col in self.df.columns:
            if pd.api.types.is_numeric_dtype(self.df[col]):
                self.numerical_cols.append(col)
            else:
                self.categorical_cols.append(col)

        # Display with Rich table
        table = Table(title="Column Type Detection", show_header=True)
        table.add_column("Type", style="cyan", no_wrap=True)
        table.add_column("Count", style="magenta")
        table.add_column("Columns", style="green")

        table.add_row(
            "Numerical",
            str(len(self.numerical_cols)),
            ", ".join(self.numerical_cols[:5]) + ("..." if len(self.numerical_cols) > 5 else "")
        )
        table.add_row(
            "Categorical",
            str(len(self.categorical_cols)),
            ", ".join(self.categorical_cols[:5]) + ("..." if len(self.categorical_cols) > 5 else "")
        )

        console.print(table)

    def get_basic_info(self) -> Dict:
        """
        Get basic information about the dataset.

        Returns:
            Dictionary containing basic dataset information
        """
        info = {
            "shape": self.df.shape,
            "n_rows": len(self.df),
            "n_columns": len(self.df.columns),
            "columns": list(self.df.columns),
            "numerical_columns": self.numerical_cols,
            "categorical_columns": self.categorical_cols,
            "memory_usage_mb": self.df.memory_usage(deep=True).sum() / 1024**2,
        }

        # Display with Rich table
        table = Table(title="Dataset Information", show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Value", style="yellow")

        table.add_row("Shape", f"{info['shape'][0]} rows × {info['shape'][1]} columns")
        table.add_row("Total Samples", f"{info['n_rows']:,}")
        table.add_row("Total Features", str(info['n_columns']))
        table.add_row("Numerical Features", str(len(info['numerical_columns'])))
        table.add_row("Categorical Features", str(len(info['categorical_columns'])))
        table.add_row("Memory Usage", f"{info['memory_usage_mb']:.2f} MB")

        console.print(table)

        return info

    def check_missing_values(self) -> pd.DataFrame:
        """
        Check for missing values in the dataset.

        Returns:
            DataFrame with missing value statistics
        """
        missing_stats = pd.DataFrame(
            {
                "missing_count": self.df.isnull().sum(),
                "missing_percentage": (self.df.isnull().sum() / len(self.df)) * 100,
            }
        )
        missing_stats = missing_stats[missing_stats["missing_count"] > 0].sort_values(
            "missing_count", ascending=False
        )

        if len(missing_stats) > 0:
            # Display with Rich table
            table = Table(title="Missing Values", show_header=True, header_style="bold red")
            table.add_column("Column", style="cyan")
            table.add_column("Missing Count", style="red")
            table.add_column("Percentage", style="yellow")

            for col, row in missing_stats.iterrows():
                table.add_row(
                    str(col),
                    f"{int(row['missing_count']):,}",
                    f"{row['missing_percentage']:.2f}%"
                )

            console.print(table)
            logger.warning(f"Found missing values in {len(missing_stats)} columns")
        else:
            console.print("[green]✓[/green] No missing values found")

        return missing_stats

    def get_descriptive_statistics(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Get descriptive statistics for numerical and categorical features.

        Returns:
            Tuple of (numerical_stats, categorical_stats)
        """
        logger.info("Computing descriptive statistics")

        # Numerical statistics
        numerical_stats = self.df[self.numerical_cols].describe()

        # Add additional statistics
        additional_stats = pd.DataFrame(
            {
                "skewness": self.df[self.numerical_cols].skew(),
                "kurtosis": self.df[self.numerical_cols].kurtosis(),
            }
        ).T

        numerical_stats = pd.concat([numerical_stats, additional_stats])

        # Categorical statistics
        if self.categorical_cols:
            categorical_stats = self.df[self.categorical_cols].describe()
        else:
            categorical_stats = pd.DataFrame()

        return numerical_stats, categorical_stats

    def detect_outliers(self, method: str = "iqr", threshold: float = 3.0) -> Dict[str, int]:
        """
        Detect outliers in numerical columns.

        Args:
            method: Method to use ('iqr' or 'zscore')
            threshold: Threshold for outlier detection

        Returns:
            Dictionary mapping column names to outlier counts
        """
        logger.info(f"Detecting outliers using {method} method")
        outlier_counts = {}

        for col in self.numerical_cols:
            if method == "iqr":
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = (self.df[col] < lower_bound) | (self.df[col] > upper_bound)
            elif method == "zscore":
                z_scores = np.abs(stats.zscore(self.df[col].dropna()))
                outliers = z_scores > threshold
            else:
                raise ValueError(f"Unknown method: {method}")

            outlier_counts[col] = outliers.sum()

        total_outliers = sum(outlier_counts.values())

        # Display with Rich table
        if outlier_counts:
            table = Table(title=f"Outlier Detection ({method.upper()} method)", show_header=True)
            table.add_column("Column", style="cyan")
            table.add_column("Outliers", style="red")
            table.add_column("Percentage", style="yellow")

            for col, count in sorted(outlier_counts.items(), key=lambda x: x[1], reverse=True):
                if count > 0:
                    percentage = (count / len(self.df)) * 100
                    table.add_row(col, f"{count:,}", f"{percentage:.2f}%")

            console.print(table)
            console.print(f"[bold]Total outliers:[/bold] [red]{total_outliers:,}[/red]")

        return outlier_counts

    def plot_distributions(self, output_dir: str) -> None:
        """
        Plot distributions of numerical features.

        Args:
            output_dir: Directory to save plots
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info("Plotting feature distributions")

        # Plot histograms for numerical features
        n_cols = len(self.numerical_cols)
        if n_cols == 0:
            logger.warning("No numerical columns to plot")
            return

        n_rows = (n_cols + 2) // 3
        fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_cols > 1 else [axes]

        for idx, col in enumerate(self.numerical_cols):
            ax = axes[idx]
            self.df[col].hist(bins=30, ax=ax, edgecolor="black", alpha=0.7)
            ax.set_title(f"Distribution of {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")

            # Add statistical info
            mean_val = self.df[col].mean()
            median_val = self.df[col].median()
            ax.axvline(mean_val, color="red", linestyle="--", label=f"Mean: {mean_val:.2f}")
            ax.axvline(
                median_val, color="green", linestyle="--", label=f"Median: {median_val:.2f}"
            )
            ax.legend()

        # Hide extra subplots
        for idx in range(n_cols, len(axes)):
            axes[idx].axis("off")

        plt.tight_layout()
        plt.savefig(output_path / "distributions.png", dpi=150, bbox_inches="tight")
        plt.close()

        logger.info(f"Saved distribution plots to {output_path / 'distributions.png'}")

    def analyze_correlations(self, threshold: float = 0.8) -> Dict[str, List[str]]:
        """
        Analyze feature correlations and identify highly correlated pairs.

        Args:
            threshold: Correlation threshold above which to flag features

        Returns:
            Dictionary of highly correlated feature pairs
        """
        if len(self.numerical_cols) < 2:
            logger.warning("Need at least 2 numerical columns for correlation analysis")
            return {}

        logger.info(f"Analyzing feature correlations (threshold={threshold})")

        # Compute correlation matrix
        corr_matrix = self.df[self.numerical_cols].corr().abs()

        # Find highly correlated pairs
        high_corr_pairs = {}
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] >= threshold:
                    feat1 = corr_matrix.columns[i]
                    feat2 = corr_matrix.columns[j]
                    pair_key = f"{feat1} ↔ {feat2}"
                    high_corr_pairs[pair_key] = corr_matrix.iloc[i, j]

        # Display with Rich table
        if high_corr_pairs:
            table = Table(
                title=f"Highly Correlated Features (|r| ≥ {threshold})",
                show_header=True,
                header_style="bold red"
            )
            table.add_column("Feature Pair", style="cyan")
            table.add_column("Correlation", style="red", justify="right")
            table.add_column("Strength", style="yellow")

            for pair, corr_val in sorted(high_corr_pairs.items(), key=lambda x: x[1], reverse=True):
                if corr_val >= 0.95:
                    strength = "Very Strong"
                elif corr_val >= 0.8:
                    strength = "Strong"
                else:
                    strength = "Moderate"

                table.add_row(pair, f"{corr_val:.3f}", strength)

            console.print(table)
            logger.warning(f"Found {len(high_corr_pairs)} highly correlated feature pairs")
        else:
            console.print(f"[green]✓[/green] No highly correlated features found (threshold={threshold})")

        return high_corr_pairs

    def plot_correlation_matrix(self, output_dir: str) -> None:
        """
        Plot correlation matrix for numerical features.

        Args:
            output_dir: Directory to save the plot
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        if len(self.numerical_cols) < 2:
            logger.warning("Need at least 2 numerical columns for correlation matrix")
            return

        logger.info("Plotting correlation matrix")

        # Compute correlation matrix
        corr_matrix = self.df[self.numerical_cols].corr()

        # Plot heatmap
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
            linewidths=1,
            cbar_kws={"shrink": 0.8},
        )
        plt.title("Feature Correlation Matrix", fontsize=16, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_path / "correlation_matrix.png", dpi=150, bbox_inches="tight")
        plt.close()

        logger.info(f"Saved correlation matrix to {output_path / 'correlation_matrix.png'}")

    def plot_boxplots(self, output_dir: str) -> None:
        """
        Plot boxplots for numerical features to visualize outliers.

        Args:
            output_dir: Directory to save the plot
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        if len(self.numerical_cols) == 0:
            logger.warning("No numerical columns to plot")
            return

        logger.info("Plotting boxplots")

        n_cols = len(self.numerical_cols)
        n_rows = (n_cols + 2) // 3
        fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_cols > 1 else [axes]

        for idx, col in enumerate(self.numerical_cols):
            ax = axes[idx]
            self.df.boxplot(column=col, ax=ax)
            ax.set_title(f"Boxplot of {col}")
            ax.set_ylabel(col)

        # Hide extra subplots
        for idx in range(n_cols, len(axes)):
            axes[idx].axis("off")

        plt.tight_layout()
        plt.savefig(output_path / "boxplots.png", dpi=150, bbox_inches="tight")
        plt.close()

        logger.info(f"Saved boxplots to {output_path / 'boxplots.png'}")

    def generate_report(self, output_dir: str, correlation_threshold: float = 0.8) -> None:
        """
        Generate a comprehensive investigation report.

        Args:
            output_dir: Directory to save the report
            correlation_threshold: Threshold for flagging correlated features
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info("Generating investigation report")

        # Get all statistics
        basic_info = self.get_basic_info()
        missing_stats = self.check_missing_values()
        numerical_stats, categorical_stats = self.get_descriptive_statistics()
        outlier_counts = self.detect_outliers()

        # Analyze correlations
        high_corr_pairs = self.analyze_correlations(threshold=correlation_threshold)

        # Generate plots
        self.plot_distributions(output_dir)
        self.plot_correlation_matrix(output_dir)
        self.plot_boxplots(output_dir)

        # Save statistics to files
        with open(output_path / "basic_info.txt", "w") as f:
            f.write("=== BASIC INFORMATION ===\n\n")
            for key, value in basic_info.items():
                f.write(f"{key}: {value}\n")

        if not missing_stats.empty:
            missing_stats.to_csv(output_path / "missing_values.csv")

        numerical_stats.to_csv(output_path / "numerical_statistics.csv")

        if not categorical_stats.empty:
            categorical_stats.to_csv(output_path / "categorical_statistics.csv")

        with open(output_path / "outlier_counts.txt", "w") as f:
            f.write("=== OUTLIER COUNTS (IQR METHOD) ===\n\n")
            for col, count in outlier_counts.items():
                f.write(f"{col}: {count}\n")

        # Save correlation analysis
        if high_corr_pairs:
            with open(output_path / "high_correlations.txt", "w") as f:
                f.write(f"=== HIGHLY CORRELATED FEATURES (threshold={correlation_threshold}) ===\n\n")
                for pair, corr_val in sorted(high_corr_pairs.items(), key=lambda x: x[1], reverse=True):
                    f.write(f"{pair}: {corr_val:.3f}\n")

        logger.info(f"Investigation report saved to {output_path}")
