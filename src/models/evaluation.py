"""Clustering evaluation metrics module."""

import logging
from typing import Dict, Optional

import numpy as np
from rich.table import Table
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

from src.utils.logger import get_console


logger = logging.getLogger(__name__)
console = get_console()


class ClusteringEvaluator:
    """Evaluate clustering results."""

    def __init__(self, X: np.ndarray, labels: np.ndarray):
        """
        Initialize the evaluator.

        Args:
            X: Input data
            labels: Cluster labels
        """
        self.X = X
        self.labels = labels
        self.n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        self.has_noise = -1 in labels

    def silhouette_coefficient(self) -> float:
        """
        Calculate Silhouette Coefficient.
        Range: [-1, 1], higher is better.

        Returns:
            Silhouette score
        """
        if self.n_clusters < 2:
            logger.warning("Need at least 2 clusters for silhouette score")
            return -1.0

        # Remove noise points for calculation
        if self.has_noise:
            mask = self.labels != -1
            X_filtered = self.X[mask]
            labels_filtered = self.labels[mask]
        else:
            X_filtered = self.X
            labels_filtered = self.labels

        score = silhouette_score(X_filtered, labels_filtered)
        logger.info(f"Silhouette Coefficient: {score:.4f}")
        return score

    def silhouette_samples_scores(self) -> np.ndarray:
        """
        Calculate silhouette scores for each sample.

        Returns:
            Array of silhouette scores
        """
        if self.n_clusters < 2:
            logger.warning("Need at least 2 clusters for silhouette scores")
            return np.array([])

        # Remove noise points
        if self.has_noise:
            mask = self.labels != -1
            X_filtered = self.X[mask]
            labels_filtered = self.labels[mask]
        else:
            X_filtered = self.X
            labels_filtered = self.labels

        scores = silhouette_samples(X_filtered, labels_filtered)
        return scores

    def davies_bouldin_index(self) -> float:
        """
        Calculate Davies-Bouldin Index.
        Range: [0, inf), lower is better.

        Returns:
            Davies-Bouldin index
        """
        if self.n_clusters < 2:
            logger.warning("Need at least 2 clusters for Davies-Bouldin index")
            return float("inf")

        # Remove noise points
        if self.has_noise:
            mask = self.labels != -1
            X_filtered = self.X[mask]
            labels_filtered = self.labels[mask]
        else:
            X_filtered = self.X
            labels_filtered = self.labels

        score = davies_bouldin_score(X_filtered, labels_filtered)
        logger.info(f"Davies-Bouldin Index: {score:.4f}")
        return score

    def calinski_harabasz_score_(self) -> float:
        """
        Calculate Calinski-Harabasz Score (Variance Ratio Criterion).
        Range: [0, inf), higher is better.

        Returns:
            Calinski-Harabasz score
        """
        if self.n_clusters < 2:
            logger.warning("Need at least 2 clusters for Calinski-Harabasz score")
            return 0.0

        # Remove noise points
        if self.has_noise:
            mask = self.labels != -1
            X_filtered = self.X[mask]
            labels_filtered = self.labels[mask]
        else:
            X_filtered = self.X
            labels_filtered = self.labels

        score = calinski_harabasz_score(X_filtered, labels_filtered)
        logger.info(f"Calinski-Harabasz Score: {score:.4f}")
        return score

    def inertia(self, cluster_centers: Optional[np.ndarray] = None) -> float:
        """
        Calculate inertia (within-cluster sum of squares).
        Only applicable for algorithms with cluster centers (e.g., K-Means).

        Args:
            cluster_centers: Cluster centers

        Returns:
            Inertia value
        """
        if cluster_centers is None:
            logger.warning("Cluster centers not provided, cannot calculate inertia")
            return float("inf")

        if self.has_noise:
            mask = self.labels != -1
            X_filtered = self.X[mask]
            labels_filtered = self.labels[mask]
        else:
            X_filtered = self.X
            labels_filtered = self.labels

        inertia_val = 0.0
        for i in range(len(cluster_centers)):
            cluster_points = X_filtered[labels_filtered == i]
            if len(cluster_points) > 0:
                inertia_val += np.sum((cluster_points - cluster_centers[i]) ** 2)

        logger.info(f"Inertia: {inertia_val:.4f}")
        return inertia_val

    def cluster_sizes(self) -> Dict[int, int]:
        """
        Get the size of each cluster.

        Returns:
            Dictionary mapping cluster label to size
        """
        unique_labels, counts = np.unique(self.labels, return_counts=True)
        sizes = dict(zip(unique_labels, counts))

        # Display with Rich table
        table = Table(title="Cluster Sizes", show_header=True, header_style="bold cyan")
        table.add_column("Cluster", style="cyan", justify="center")
        table.add_column("Size", style="magenta", justify="right")
        table.add_column("Percentage", style="yellow", justify="right")

        total_samples = len(self.labels)
        for label, size in sorted(sizes.items()):
            percentage = (size / total_samples) * 100
            label_str = "Noise" if label == -1 else f"Cluster {label}"
            table.add_row(label_str, f"{size:,}", f"{percentage:.1f}%")

        console.print(table)

        return sizes

    def evaluate_all(self, cluster_centers: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Evaluate all metrics.

        Args:
            cluster_centers: Cluster centers (optional)

        Returns:
            Dictionary of all evaluation metrics
        """
        logger.info("Evaluating all clustering metrics")

        metrics = {
            "n_clusters": self.n_clusters,
            "silhouette_score": self.silhouette_coefficient(),
            "davies_bouldin_index": self.davies_bouldin_index(),
            "calinski_harabasz_score": self.calinski_harabasz_score_(),
        }

        if cluster_centers is not None:
            metrics["inertia"] = self.inertia(cluster_centers)

        # Add cluster size information
        sizes = self.cluster_sizes()
        if self.has_noise:
            metrics["n_noise_points"] = sizes.get(-1, 0)

        # Calculate cluster balance (std of cluster sizes)
        valid_sizes = [s for label, s in sizes.items() if label != -1]
        if valid_sizes:
            metrics["cluster_size_std"] = float(np.std(valid_sizes))
            metrics["cluster_size_mean"] = float(np.mean(valid_sizes))
            metrics["cluster_size_min"] = int(np.min(valid_sizes))
            metrics["cluster_size_max"] = int(np.max(valid_sizes))

        # Display metrics with Rich table
        table = Table(title="Clustering Evaluation Metrics", show_header=True, header_style="bold green")
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Value", style="yellow", justify="right")
        table.add_column("Description", style="white")

        table.add_row(
            "Number of Clusters",
            str(metrics["n_clusters"]),
            "Total clusters found"
        )
        table.add_row(
            "Silhouette Score",
            f"{metrics['silhouette_score']:.4f}",
            "Higher is better [-1, 1]"
        )
        table.add_row(
            "Davies-Bouldin Index",
            f"{metrics['davies_bouldin_index']:.4f}",
            "Lower is better [0, ∞)"
        )
        table.add_row(
            "Calinski-Harabasz Score",
            f"{metrics['calinski_harabasz_score']:.2f}",
            "Higher is better [0, ∞)"
        )

        if "inertia" in metrics:
            table.add_row(
                "Inertia",
                f"{metrics['inertia']:.2f}",
                "Within-cluster sum of squares"
            )

        if "n_noise_points" in metrics:
            table.add_row(
                "Noise Points",
                str(metrics["n_noise_points"]),
                "Samples not assigned to any cluster"
            )

        console.print(table)

        return metrics

    def get_cluster_summary(self) -> Dict:
        """
        Get a summary of clustering results.

        Returns:
            Dictionary with clustering summary
        """
        summary = {
            "n_samples": len(self.labels),
            "n_clusters": self.n_clusters,
            "has_noise": self.has_noise,
            "cluster_sizes": self.cluster_sizes(),
        }

        return summary


def find_optimal_k(
    X: np.ndarray,
    k_range: range,
    method: str = "silhouette",
    random_state: int = 42,
) -> int:
    """
    Find optimal number of clusters using elbow method or silhouette analysis.

    Args:
        X: Input data
        k_range: Range of k values to try
        method: Method to use ('silhouette', 'inertia', 'calinski_harabasz')
        random_state: Random seed for reproducibility

    Returns:
        Optimal number of clusters
    """
    from sklearn.cluster import KMeans

    logger.info(f"Finding optimal k using {method} method")

    scores = []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X)

        if method == "silhouette":
            score = silhouette_score(X, labels)
        elif method == "inertia":
            score = -kmeans.inertia_  # Negative because we want to maximize
        elif method == "calinski_harabasz":
            score = calinski_harabasz_score(X, labels)
        else:
            raise ValueError(f"Unknown method: {method}")

        scores.append(score)
        logger.info(f"k={k}: {method}={score:.4f}")

    # Find the best k
    optimal_k = k_range[np.argmax(scores)]
    logger.info(f"Optimal k: {optimal_k}")

    return optimal_k


def find_optimal_dbscan_params(
    X: np.ndarray,
    eps_range: Optional[np.ndarray] = None,
    min_samples_range: Optional[range] = None,
    method: str = "silhouette",
) -> Dict[str, float]:
    """
    Find optimal DBSCAN parameters using grid search.

    Args:
        X: Input data
        eps_range: Range of eps values to try (if None, auto-generated from k-distance)
        min_samples_range: Range of min_samples values to try (if None, uses range(3, 11))
        method: Method to use ('silhouette', 'n_clusters')

    Returns:
        Dictionary with optimal eps and min_samples
    """
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors

    logger.info("Finding optimal DBSCAN parameters")

    # Auto-generate eps range using k-distance graph
    if eps_range is None:
        k = 4  # typical starting point
        nbrs = NearestNeighbors(n_neighbors=k).fit(X)
        distances, _ = nbrs.kneighbors(X)
        k_distances = np.sort(distances[:, -1])

        # Use percentiles to get reasonable eps range
        eps_min = np.percentile(k_distances, 5)
        eps_max = np.percentile(k_distances, 95)
        eps_range = np.linspace(eps_min, eps_max, 10)
        logger.info(f"Auto-generated eps range: [{eps_min:.4f}, {eps_max:.4f}]")

    if min_samples_range is None:
        min_samples_range = range(3, 11)

    best_score = -1
    best_params = {"eps": eps_range[0], "min_samples": min_samples_range[0]}
    best_n_clusters = 0

    for eps in eps_range:
        for min_samples in min_samples_range:
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            labels = dbscan.fit_predict(X)

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)

            # Skip if no clusters or all noise
            if n_clusters < 2 or n_noise == len(labels):
                continue

            # Calculate score
            if method == "silhouette":
                mask = labels != -1
                if np.sum(mask) > 0:
                    score = silhouette_score(X[mask], labels[mask])
                else:
                    score = -1
            elif method == "n_clusters":
                # Prefer more clusters but penalize too much noise
                noise_ratio = n_noise / len(labels)
                score = n_clusters * (1 - noise_ratio)
            else:
                raise ValueError(f"Unknown method: {method}")

            logger.debug(
                f"eps={eps:.4f}, min_samples={min_samples}: "
                f"n_clusters={n_clusters}, noise={n_noise}, score={score:.4f}"
            )

            if score > best_score:
                best_score = score
                best_params = {"eps": eps, "min_samples": min_samples}
                best_n_clusters = n_clusters

    logger.info(
        f"Optimal DBSCAN params: eps={best_params['eps']:.4f}, "
        f"min_samples={best_params['min_samples']}, "
        f"score={best_score:.4f}, n_clusters={best_n_clusters}"
    )

    return best_params
