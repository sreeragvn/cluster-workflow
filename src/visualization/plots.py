"""Visualization module for clustering results."""

import logging
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.utils.logger import get_console


logger = logging.getLogger(__name__)
console = get_console()

# Set style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 8)


class ClusterVisualizer:
    """Visualize clustering results."""

    def __init__(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        feature_names: Optional[List[str]] = None,
        random_state: int = 42,
    ):
        """
        Initialize the visualizer.

        Args:
            X: Input data
            labels: Cluster labels
            feature_names: Names of features
            random_state: Random seed for reproducibility
        """
        self.X = X
        self.labels = labels
        self.random_state = random_state
        self.feature_names = feature_names or [f"Feature_{i}" for i in range(X.shape[1])]
        self.n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        self.has_noise = -1 in labels

    def plot_2d_scatter(
        self,
        embedding: Optional[np.ndarray] = None,
        method: str = "pca",
        output_path: Optional[str] = None,
        title: Optional[str] = None,
    ) -> None:
        """
        Plot 2D scatter plot of clusters.

        Args:
            embedding: Pre-computed 2D embedding (if None, will compute using method)
            method: Dimensionality reduction method ('pca', 'tsne', 'umap')
            output_path: Path to save the plot
            title: Plot title
        """
        logger.info(f"Creating 2D scatter plot using {method}")

        if embedding is None:
            if method == "pca":
                reducer = PCA(n_components=2, random_state=self.random_state)
                embedding = reducer.fit_transform(self.X)
            elif method == "tsne":
                reducer = TSNE(n_components=2, random_state=self.random_state)
                embedding = reducer.fit_transform(self.X)
            elif method == "umap":
                import umap
                reducer = umap.UMAP(n_components=2, random_state=self.random_state)
                embedding = reducer.fit_transform(self.X)
            else:
                raise ValueError(f"Unknown method: {method}")

        plt.figure(figsize=(12, 8))

        # Create color palette
        unique_labels = sorted(set(self.labels))
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

        # Plot each cluster
        for idx, label in enumerate(unique_labels):
            mask = self.labels == label
            if label == -1:
                # Noise points
                plt.scatter(
                    embedding[mask, 0],
                    embedding[mask, 1],
                    c="gray",
                    marker="x",
                    s=50,
                    alpha=0.5,
                    label="Noise",
                )
            else:
                plt.scatter(
                    embedding[mask, 0],
                    embedding[mask, 1],
                    c=[colors[idx]],
                    marker="o",
                    s=100,
                    alpha=0.7,
                    edgecolors="black",
                    linewidths=0.5,
                    label=f"Cluster {label}",
                )

        plt.xlabel(f"{method.upper()} Component 1", fontsize=12)
        plt.ylabel(f"{method.upper()} Component 2", fontsize=12)
        plt.title(title or f"Cluster Visualization ({method.upper()})", fontsize=14, fontweight="bold")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved plot to {output_path}")

        plt.close()

    def plot_3d_scatter(
        self,
        embedding: Optional[np.ndarray] = None,
        method: str = "pca",
        output_path: Optional[str] = None,
        title: Optional[str] = None,
    ) -> None:
        """
        Plot 3D scatter plot of clusters.

        Args:
            embedding: Pre-computed 3D embedding (if None, will compute using method)
            method: Dimensionality reduction method ('pca', 'tsne', 'umap')
            output_path: Path to save the plot
            title: Plot title
        """
        logger.info(f"Creating 3D scatter plot using {method}")

        if embedding is None:
            if method == "pca":
                reducer = PCA(n_components=3, random_state=self.random_state)
                embedding = reducer.fit_transform(self.X)
            elif method == "tsne":
                reducer = TSNE(n_components=3, random_state=self.random_state)
                embedding = reducer.fit_transform(self.X)
            elif method == "umap":
                import umap
                reducer = umap.UMAP(n_components=3, random_state=self.random_state)
                embedding = reducer.fit_transform(self.X)
            else:
                raise ValueError(f"Unknown method: {method}")

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection="3d")

        # Create color palette
        unique_labels = sorted(set(self.labels))
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

        # Plot each cluster
        for idx, label in enumerate(unique_labels):
            mask = self.labels == label
            if label == -1:
                ax.scatter(
                    embedding[mask, 0],
                    embedding[mask, 1],
                    embedding[mask, 2],
                    c="gray",
                    marker="x",
                    s=50,
                    alpha=0.5,
                    label="Noise",
                )
            else:
                ax.scatter(
                    embedding[mask, 0],
                    embedding[mask, 1],
                    embedding[mask, 2],
                    c=[colors[idx]],
                    marker="o",
                    s=100,
                    alpha=0.7,
                    edgecolors="black",
                    linewidths=0.5,
                    label=f"Cluster {label}",
                )

        ax.set_xlabel(f"{method.upper()} 1")
        ax.set_ylabel(f"{method.upper()} 2")
        ax.set_zlabel(f"{method.upper()} 3")
        ax.set_title(title or f"3D Cluster Visualization ({method.upper()})", fontweight="bold")
        ax.legend()

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved plot to {output_path}")

        plt.close()

    def plot_cluster_sizes(self, output_path: Optional[str] = None) -> None:
        """
        Plot cluster size distribution.

        Args:
            output_path: Path to save the plot
        """
        logger.info("Creating cluster size plot")

        unique_labels, counts = np.unique(self.labels, return_counts=True)

        plt.figure(figsize=(10, 6))
        colors = ["gray" if label == -1 else f"C{label}" for label in unique_labels]
        labels_str = ["Noise" if label == -1 else f"Cluster {label}" for label in unique_labels]

        plt.bar(range(len(unique_labels)), counts, color=colors, edgecolor="black", linewidth=1.2)
        plt.xlabel("Cluster", fontsize=12)
        plt.ylabel("Number of Samples", fontsize=12)
        plt.title("Cluster Size Distribution", fontsize=14, fontweight="bold")
        plt.xticks(range(len(unique_labels)), labels_str, rotation=45)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved plot to {output_path}")

        plt.close()

    def plot_silhouette_analysis(self, silhouette_samples: np.ndarray, output_path: Optional[str] = None) -> None:
        """
        Plot silhouette analysis.

        Args:
            silhouette_samples: Silhouette scores for each sample
            output_path: Path to save the plot
        """
        logger.info("Creating silhouette analysis plot")

        # Check if we have valid silhouette samples
        if silhouette_samples is None or len(silhouette_samples) == 0:
            logger.warning("No valid silhouette samples. Skipping silhouette analysis plot.")
            return

        # Check if we have at least 2 clusters
        unique_labels = sorted([l for l in set(self.labels) if l != -1])
        if len(unique_labels) < 2:
            logger.warning("Need at least 2 clusters for silhouette analysis. Skipping silhouette plot.")
            return

        fig, ax = plt.subplots(figsize=(12, 8))

        y_lower = 10

        for i, label in enumerate(unique_labels):
            # Get silhouette scores for cluster
            mask = self.labels == label
            cluster_silhouette_values = silhouette_samples[mask[self.labels != -1]]
            cluster_silhouette_values.sort()

            size_cluster = cluster_silhouette_values.shape[0]
            y_upper = y_lower + size_cluster

            color = plt.cm.tab10(i / len(unique_labels))
            ax.fill_betweenx(
                np.arange(y_lower, y_upper),
                0,
                cluster_silhouette_values,
                facecolor=color,
                edgecolor=color,
                alpha=0.7,
            )

            # Label the silhouette plots
            ax.text(-0.05, y_lower + 0.5 * size_cluster, f"Cluster {label}")

            y_lower = y_upper + 10

        ax.set_xlabel("Silhouette Coefficient", fontsize=12)
        ax.set_ylabel("Cluster", fontsize=12)
        ax.set_title("Silhouette Analysis", fontsize=14, fontweight="bold")

        # Average silhouette score
        silhouette_avg = np.mean(silhouette_samples)
        ax.axvline(x=silhouette_avg, color="red", linestyle="--", label=f"Average: {silhouette_avg:.3f}")
        ax.legend()

        plt.tight_layout()

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved plot to {output_path}")

        plt.close()

    def plot_feature_distributions(self, output_path: Optional[str] = None) -> None:
        """
        Plot feature distributions by cluster.

        Args:
            output_path: Path to save the plot
        """
        logger.info("Creating feature distribution plots")

        n_features = self.X.shape[1]
        n_cols = min(3, n_features)
        n_rows = (n_features + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]

        for i in range(n_features):
            ax = axes[i]

            # Create DataFrame for easier plotting
            df_plot = pd.DataFrame(
                {"feature": self.X[:, i], "cluster": self.labels}
            )

            # Plot distributions by cluster
            for label in sorted(set(self.labels)):
                if label == -1:
                    continue
                data = df_plot[df_plot["cluster"] == label]["feature"]
                ax.hist(data, alpha=0.6, label=f"Cluster {label}", bins=20, edgecolor="black")

            ax.set_xlabel(self.feature_names[i], fontsize=10)
            ax.set_ylabel("Frequency", fontsize=10)
            ax.set_title(f"Distribution of {self.feature_names[i]}", fontsize=11)
            ax.legend()

        # Hide extra subplots
        for i in range(n_features, len(axes)):
            axes[i].axis("off")

        plt.tight_layout()

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved plot to {output_path}")

        plt.close()

    def plot_cluster_profiles(self, output_path: Optional[str] = None) -> None:
        """
        Plot cluster profiles (average feature values per cluster).

        Args:
            output_path: Path to save the plot
        """
        logger.info("Creating cluster profile plot")

        # Calculate mean feature values per cluster
        df = pd.DataFrame(self.X, columns=self.feature_names)
        df["cluster"] = self.labels

        # Exclude noise points
        df_clean = df[df["cluster"] != -1]

        # Check if there are any valid clusters
        if len(df_clean) == 0:
            logger.warning("No valid clusters found (all points are noise). Skipping cluster profiles plot.")
            return

        cluster_profiles = df_clean.groupby("cluster").mean()

        # Create heatmap
        plt.figure(figsize=(12, max(6, self.n_clusters)))
        sns.heatmap(
            cluster_profiles.T,
            annot=True,
            fmt=".2f",
            cmap="RdYlBu_r",
            center=0,
            cbar_kws={"label": "Normalized Value"},
            linewidths=0.5,
        )
        plt.xlabel("Cluster", fontsize=12)
        plt.ylabel("Feature", fontsize=12)
        plt.title("Cluster Profiles (Mean Feature Values)", fontsize=14, fontweight="bold")
        plt.tight_layout()

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved plot to {output_path}")

        plt.close()

    def plot_pairwise_features(self, max_features: int = 4, output_path: Optional[str] = None) -> None:
        """
        Plot pairwise feature scatter plots (pairplot).

        Args:
            max_features: Maximum number of features to include
            output_path: Path to save the plot
        """
        logger.info("Creating pairwise feature plot")

        # Select top features by variance
        n_features = min(max_features, self.X.shape[1])
        feature_vars = np.var(self.X, axis=0)
        top_feature_indices = np.argsort(feature_vars)[-n_features:]

        df_plot = pd.DataFrame(
            self.X[:, top_feature_indices],
            columns=[self.feature_names[i] for i in top_feature_indices],
        )
        df_plot["Cluster"] = [f"Cluster {l}" if l != -1 else "Noise" for l in self.labels]

        # Create pairplot
        g = sns.pairplot(
            df_plot,
            hue="Cluster",
            palette="tab10",
            plot_kws={"alpha": 0.6, "s": 50, "edgecolor": "black", "linewidth": 0.5},
            diag_kind="kde",
        )
        g.fig.suptitle("Pairwise Feature Relationships", y=1.01, fontsize=14, fontweight="bold")

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved plot to {output_path}")

        plt.close()

    def generate_all_plots(self, output_dir: str, silhouette_samples: Optional[np.ndarray] = None) -> None:
        """
        Generate all visualization plots.

        Args:
            output_dir: Directory to save plots
            silhouette_samples: Silhouette scores for each sample (optional)
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Define all plot tasks
        plot_tasks = [
            ("2D Scatter (PCA)", lambda: self.plot_2d_scatter(method="pca", output_path=str(output_path / "clusters_2d_pca.png"))),
            ("2D Scatter (t-SNE)", lambda: self.plot_2d_scatter(method="tsne", output_path=str(output_path / "clusters_2d_tsne.png"))),
        ]

        if self.X.shape[1] >= 3:
            plot_tasks.append(("3D Scatter (PCA)", lambda: self.plot_3d_scatter(method="pca", output_path=str(output_path / "clusters_3d_pca.png"))))

        plot_tasks.extend([
            ("Cluster Sizes", lambda: self.plot_cluster_sizes(output_path=str(output_path / "cluster_sizes.png"))),
            ("Cluster Profiles", lambda: self.plot_cluster_profiles(output_path=str(output_path / "cluster_profiles.png"))),
            ("Feature Distributions", lambda: self.plot_feature_distributions(output_path=str(output_path / "feature_distributions.png"))),
        ])

        if self.X.shape[1] <= 10:
            plot_tasks.append(("Pairwise Features", lambda: self.plot_pairwise_features(output_path=str(output_path / "pairwise_features.png"))))

        if silhouette_samples is not None:
            plot_tasks.append(("Silhouette Analysis", lambda: self.plot_silhouette_analysis(silhouette_samples, output_path=str(output_path / "silhouette_analysis.png"))))

        # Generate plots with progress bar
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("[cyan]Generating visualizations...", total=len(plot_tasks))

            for plot_name, plot_func in plot_tasks:
                progress.update(task, description=f"[cyan]Generating {plot_name}...")
                plot_func()
                progress.advance(task)

        console.print(f"[green]✓[/green] All visualizations saved to [cyan]{output_dir}[/cyan]")
