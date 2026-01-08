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


# ==============================================================================
# Core Infrastructure Functions for Hyperparameter Tuning
# ==============================================================================


def estimate_distance_range(
    X: np.ndarray,
    k: int = 10,
    percentile_low: float = 5.0,
    percentile_high: float = 95.0,
) -> tuple[float, float]:
    """
    Estimate reasonable distance range for eps, max_eps, or threshold parameters.

    Uses k-nearest neighbor distances to auto-estimate appropriate range.

    Args:
        X: Input data
        k: Number of neighbors to consider
        percentile_low: Lower percentile for range
        percentile_high: Upper percentile for range

    Returns:
        Tuple of (min_distance, max_distance)
    """
    from sklearn.neighbors import NearestNeighbors

    k = min(k, len(X) // 20 + 1)  # Ensure k is not too large
    k = max(2, k)  # Ensure k is at least 2

    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    distances, _ = nbrs.kneighbors(X)
    k_distances = np.sort(distances[:, -1])

    range_min = np.percentile(k_distances, percentile_low)
    range_max = np.percentile(k_distances, percentile_high)

    # Ensure we have a valid range
    if range_min == range_max:
        range_min = k_distances.min()
        range_max = k_distances.max()

    logger.debug(f"Estimated distance range: [{range_min:.4f}, {range_max:.4f}]")
    return range_min, range_max


def penalize_extreme_clusters(
    score: float,
    n_clusters: int,
    min_k: int = 2,
    max_k: int = 15,
    penalty_factor: float = 0.5,
) -> float:
    """
    Penalize configurations with too few or too many clusters.

    Useful for algorithms that auto-determine cluster count.

    Args:
        score: Original score
        n_clusters: Number of clusters found
        min_k: Minimum acceptable clusters
        max_k: Maximum acceptable clusters
        penalty_factor: How much to reduce score (0.5 = 50% reduction)

    Returns:
        Penalized score
    """
    if n_clusters < min_k or n_clusters > max_k:
        penalized_score = score * penalty_factor
        logger.debug(
            f"Penalizing n_clusters={n_clusters}: {score:.4f} -> {penalized_score:.4f}"
        )
        return penalized_score
    return score


def grid_parameter_search(
    X: np.ndarray,
    param_grid: Dict[str, list],
    model_builder: callable,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Generic grid search for hyperparameter tuning.

    Args:
        X: Input data
        param_grid: Dictionary mapping parameter names to lists of values
        model_builder: Function that creates and fits model given parameters
                      Should return (labels, n_clusters, score_info)
        metric: Evaluation metric ('silhouette', 'calinski_harabasz', 'davies_bouldin')
        random_state: Random seed

    Returns:
        Dictionary with best parameters and score
    """
    from itertools import product

    logger.info(f"Starting grid search with metric: {metric}")

    # Generate all combinations
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    combinations = list(product(*param_values))

    logger.info(f"Testing {len(combinations)} parameter combinations")

    best_score = -np.inf
    best_params = {}
    best_n_clusters = 0

    for combo in combinations:
        params = dict(zip(param_names, combo))

        try:
            # Build and fit model
            labels, n_clusters, extra_info = model_builder(X, params, random_state)

            # Skip invalid configurations
            if n_clusters < 2:
                logger.debug(f"Skipping {params}: n_clusters={n_clusters}")
                continue

            # Calculate score
            evaluator = ClusteringEvaluator(X, labels)
            if metric == "silhouette":
                score = evaluator.silhouette_coefficient()
            elif metric == "calinski_harabasz":
                score = evaluator.calinski_harabasz_index()
            elif metric == "davies_bouldin":
                score = -evaluator.davies_bouldin_index()  # Negative because lower is better
            else:
                raise ValueError(f"Unknown metric: {metric}")

            logger.debug(f"{params}: score={score:.4f}, n_clusters={n_clusters}")

            if score > best_score:
                best_score = score
                best_params = params.copy()
                best_n_clusters = n_clusters

        except Exception as e:
            logger.debug(f"Skipping {params}: {e}")
            continue

    logger.info(
        f"Best parameters: {best_params}, score={best_score:.4f}, n_clusters={best_n_clusters}"
    )

    result = best_params.copy()
    result["best_score"] = best_score
    result["n_clusters"] = best_n_clusters

    return result


def random_parameter_search(
    X: np.ndarray,
    param_distributions: Dict[str, any],
    model_builder: callable,
    n_iter: int = 30,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Generic random search for hyperparameter tuning.

    Args:
        X: Input data
        param_distributions: Dictionary mapping parameter names to:
                           - tuple (min, max) for continuous uniform sampling
                           - list for categorical/discrete sampling
        model_builder: Function that creates and fits model given parameters
        n_iter: Number of random samples to try
        metric: Evaluation metric ('silhouette', 'calinski_harabasz', 'davies_bouldin')
        random_state: Random seed

    Returns:
        Dictionary with best parameters and score
    """
    logger.info(f"Starting random search with {n_iter} iterations, metric: {metric}")

    np.random.seed(random_state)
    best_score = -np.inf
    best_params = {}
    best_n_clusters = 0

    for i in range(n_iter):
        # Sample parameters
        params = {}
        for param_name, distribution in param_distributions.items():
            if isinstance(distribution, tuple) and len(distribution) == 2:
                # Continuous range (min, max)
                params[param_name] = np.random.uniform(distribution[0], distribution[1])
            elif isinstance(distribution, list):
                # Categorical or discrete
                params[param_name] = np.random.choice(distribution)
            else:
                raise ValueError(f"Invalid distribution for {param_name}: {distribution}")

        try:
            # Build and fit model
            labels, n_clusters, extra_info = model_builder(X, params, random_state)

            # Skip invalid configurations
            if n_clusters < 2:
                logger.debug(f"Iteration {i+1}: Skipping {params}: n_clusters={n_clusters}")
                continue

            # Calculate score
            evaluator = ClusteringEvaluator(X, labels)
            if metric == "silhouette":
                score = evaluator.silhouette_coefficient()
            elif metric == "calinski_harabasz":
                score = evaluator.calinski_harabasz_index()
            elif metric == "davies_bouldin":
                score = -evaluator.davies_bouldin_index()
            else:
                raise ValueError(f"Unknown metric: {metric}")

            logger.debug(f"Iteration {i+1}: {params}: score={score:.4f}, n_clusters={n_clusters}")

            if score > best_score:
                best_score = score
                best_params = params.copy()
                best_n_clusters = n_clusters

        except Exception as e:
            logger.debug(f"Iteration {i+1}: Skipping {params}: {e}")
            continue

    logger.info(
        f"Best parameters: {best_params}, score={best_score:.4f}, n_clusters={best_n_clusters}"
    )

    result = best_params.copy()
    result["best_score"] = best_score
    result["n_clusters"] = best_n_clusters

    return result


def optuna_parameter_search(
    X: np.ndarray,
    param_space: Dict[str, any],
    model_builder: callable,
    n_trials: int = 30,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Bayesian optimization using Optuna for expensive objective functions.

    Ideal for deep learning methods where each trial is costly.

    Args:
        X: Input data
        param_space: Dictionary defining parameter search space:
                    - 'type': 'categorical', 'int', 'float', 'loguniform'
                    - 'values': list (for categorical) or (min, max) tuple
        model_builder: Function that creates and fits model given parameters
        n_trials: Number of Optuna trials
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with best parameters and score
    """
    try:
        import optuna
        from optuna.samplers import TPESampler
    except ImportError:
        logger.error(
            "Optuna not installed. Install with: pip install optuna>=3.0.0\n"
            "Falling back to random search..."
        )
        # Fall back to random search
        param_distributions = {}
        for param_name, config in param_space.items():
            if config["type"] == "categorical":
                param_distributions[param_name] = config["values"]
            else:
                param_distributions[param_name] = tuple(config["values"])
        return random_parameter_search(
            X, param_distributions, model_builder, n_iter=n_trials, metric=metric, random_state=random_state
        )

    logger.info(f"Starting Optuna optimization with {n_trials} trials, metric: {metric}")

    # Suppress Optuna's verbose output
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        """Optuna objective function."""
        # Sample parameters based on configuration
        params = {}
        for param_name, config in param_space.items():
            if config["type"] == "categorical":
                params[param_name] = trial.suggest_categorical(param_name, config["values"])
            elif config["type"] == "int":
                params[param_name] = trial.suggest_int(param_name, config["values"][0], config["values"][1])
            elif config["type"] == "float":
                params[param_name] = trial.suggest_float(param_name, config["values"][0], config["values"][1])
            elif config["type"] == "loguniform":
                params[param_name] = trial.suggest_float(
                    param_name, config["values"][0], config["values"][1], log=True
                )
            else:
                raise ValueError(f"Unknown parameter type: {config['type']}")

        try:
            # Build and fit model
            labels, n_clusters, extra_info = model_builder(X, params, random_state)

            # Skip invalid configurations
            if n_clusters < 2:
                return -1.0

            # Calculate score
            evaluator = ClusteringEvaluator(X, labels)
            if metric == "silhouette":
                score = evaluator.silhouette_coefficient()
            elif metric == "calinski_harabasz":
                score = evaluator.calinski_harabasz_index() / 1000.0  # Normalize
            elif metric == "davies_bouldin":
                score = -evaluator.davies_bouldin_index()
            else:
                raise ValueError(f"Unknown metric: {metric}")

            return score

        except Exception as e:
            logger.debug(f"Trial failed: {e}")
            return -1.0

    # Create study and optimize
    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    # Get best parameters
    best_params = study.best_params
    best_score = study.best_value

    # Get n_clusters for best params
    labels, n_clusters, _ = model_builder(X, best_params, random_state)

    logger.info(
        f"Best parameters (Optuna): {best_params}, score={best_score:.4f}, n_clusters={n_clusters}"
    )

    result = best_params.copy()
    result["best_score"] = best_score
    result["n_clusters"] = n_clusters

    return result


# ==============================================================================
# Algorithm-Specific Tuning Functions
# ==============================================================================


def find_optimal_kmeans_params(
    X: np.ndarray,
    k_range_min: int = 2,
    k_range_max: int = 10,
    init_options: list = None,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal K-Means parameters (n_clusters and init method).

    Args:
        X: Input data
        k_range_min: Minimum number of clusters
        k_range_max: Maximum number of clusters
        init_options: List of init methods to try (default: ['k-means++', 'random'])
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    from sklearn.cluster import KMeans

    if init_options is None:
        init_options = ['k-means++', 'random']

    param_grid = {
        'n_clusters': list(range(k_range_min, k_range_max + 1)),
        'init': init_options,
    }

    def model_builder(X, params, random_state):
        kmeans = KMeans(
            n_clusters=params['n_clusters'],
            init=params['init'],
            random_state=random_state,
            n_init=10
        )
        labels = kmeans.fit_predict(X)
        n_clusters = params['n_clusters']
        return labels, n_clusters, {}

    result = grid_parameter_search(X, param_grid, model_builder, metric, random_state)
    return {k: v for k, v in result.items() if k not in ['best_score']}


def find_optimal_hierarchical_params(
    X: np.ndarray,
    k_range_min: int = 2,
    k_range_max: int = 10,
    linkage_options: list = None,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal Hierarchical clustering parameters (n_clusters and linkage).

    Args:
        X: Input data
        k_range_min: Minimum number of clusters
        k_range_max: Maximum number of clusters
        linkage_options: List of linkage methods (default: ['ward', 'complete', 'average', 'single'])
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    from sklearn.cluster import AgglomerativeClustering

    if linkage_options is None:
        linkage_options = ['ward', 'complete', 'average', 'single']

    param_grid = {
        'n_clusters': list(range(k_range_min, k_range_max + 1)),
        'linkage': linkage_options,
    }

    def model_builder(X, params, random_state):
        model = AgglomerativeClustering(
            n_clusters=params['n_clusters'],
            linkage=params['linkage']
        )
        labels = model.fit_predict(X)
        n_clusters = params['n_clusters']
        return labels, n_clusters, {}

    result = grid_parameter_search(X, param_grid, model_builder, metric, random_state)
    return {k: v for k, v in result.items() if k not in ['best_score']}


def find_optimal_gmm_params(
    X: np.ndarray,
    k_range_min: int = 2,
    k_range_max: int = 10,
    covariance_options: list = None,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal Gaussian Mixture Model parameters (n_components and covariance_type).

    Args:
        X: Input data
        k_range_min: Minimum number of components
        k_range_max: Maximum number of components
        covariance_options: List of covariance types (default: ['full', 'tied', 'diag', 'spherical'])
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    from sklearn.mixture import GaussianMixture

    if covariance_options is None:
        covariance_options = ['full', 'tied', 'diag', 'spherical']

    param_grid = {
        'n_components': list(range(k_range_min, k_range_max + 1)),
        'covariance_type': covariance_options,
    }

    def model_builder(X, params, random_state):
        gmm = GaussianMixture(
            n_components=params['n_components'],
            covariance_type=params['covariance_type'],
            random_state=random_state
        )
        labels = gmm.fit_predict(X)
        n_clusters = params['n_components']
        return labels, n_clusters, {}

    result = grid_parameter_search(X, param_grid, model_builder, metric, random_state)
    return {k: v for k, v in result.items() if k not in ['best_score']}


def find_optimal_spectral_params(
    X: np.ndarray,
    k_range_min: int = 2,
    k_range_max: int = 10,
    affinity_options: list = None,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal Spectral clustering parameters (n_clusters and affinity).

    Args:
        X: Input data
        k_range_min: Minimum number of clusters
        k_range_max: Maximum number of clusters
        affinity_options: List of affinity types (default: ['rbf', 'nearest_neighbors'])
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    from sklearn.cluster import SpectralClustering

    if affinity_options is None:
        affinity_options = ['rbf', 'nearest_neighbors']

    param_grid = {
        'n_clusters': list(range(k_range_min, k_range_max + 1)),
        'affinity': affinity_options,
    }

    def model_builder(X, params, random_state):
        model = SpectralClustering(
            n_clusters=params['n_clusters'],
            affinity=params['affinity'],
            random_state=random_state
        )
        labels = model.fit_predict(X)
        n_clusters = params['n_clusters']
        return labels, n_clusters, {}

    result = grid_parameter_search(X, param_grid, model_builder, metric, random_state)
    return {k: v for k, v in result.items() if k not in ['best_score']}


def find_optimal_minibatch_kmeans_params(
    X: np.ndarray,
    k_range_min: int = 2,
    k_range_max: int = 10,
    batch_size_options: list = None,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal Mini-Batch K-Means parameters (n_clusters and batch_size).

    Args:
        X: Input data
        k_range_min: Minimum number of clusters
        k_range_max: Maximum number of clusters
        batch_size_options: List of batch sizes (default: [50, 100, 200])
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    from sklearn.cluster import MiniBatchKMeans

    if batch_size_options is None:
        batch_size_options = [50, 100, 200]

    param_grid = {
        'n_clusters': list(range(k_range_min, k_range_max + 1)),
        'batch_size': batch_size_options,
    }

    def model_builder(X, params, random_state):
        model = MiniBatchKMeans(
            n_clusters=params['n_clusters'],
            batch_size=params['batch_size'],
            random_state=random_state
        )
        labels = model.fit_predict(X)
        n_clusters = params['n_clusters']
        return labels, n_clusters, {}

    result = grid_parameter_search(X, param_grid, model_builder, metric, random_state)
    return {k: v for k, v in result.items() if k not in ['best_score']}


def find_optimal_hdbscan_params(
    X: np.ndarray,
    min_cluster_size_options: list = None,
    min_samples_options: list = None,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal HDBSCAN parameters (min_cluster_size and min_samples).

    Args:
        X: Input data
        min_cluster_size_options: List of min_cluster_size values
        min_samples_options: List of min_samples values
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    import hdbscan

    # Auto-scale based on dataset size
    n_samples = len(X)
    if min_cluster_size_options is None:
        if n_samples < 500:
            min_cluster_size_options = [5, 10, 15, 20]
        elif n_samples < 5000:
            min_cluster_size_options = [5, 10, 15, 20, 25, 30, 50]
        else:
            min_cluster_size_options = [10, 20, 30, 50, 100]

    if min_samples_options is None:
        min_samples_options = [1, 3, 5, 7, 10, 15, 20]

    param_grid = {
        'min_cluster_size': min_cluster_size_options,
        'min_samples': min_samples_options,
    }

    def model_builder(X, params, random_state):
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=params['min_cluster_size'],
            min_samples=params['min_samples']
        )
        labels = clusterer.fit_predict(X)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        return labels, n_clusters, {}

    result = grid_parameter_search(X, param_grid, model_builder, metric, random_state)
    return {k: v for k, v in result.items() if k not in ['best_score']}


def find_optimal_birch_params(
    X: np.ndarray,
    k_range_min: int = 2,
    k_range_max: int = 10,
    threshold_range: tuple = None,
    n_random_samples: int = 40,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal BIRCH parameters (n_clusters and threshold).

    Args:
        X: Input data
        k_range_min: Minimum number of clusters
        k_range_max: Maximum number of clusters
        threshold_range: Tuple (min, max) for threshold (auto-estimated if None)
        n_random_samples: Number of random threshold values to try
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    from sklearn.cluster import Birch

    # Auto-estimate threshold range if not provided
    if threshold_range is None:
        dist_min, dist_max = estimate_distance_range(X, k=10)
        threshold_range = (dist_min, dist_max)
        logger.info(f"Auto-estimated threshold range: [{dist_min:.4f}, {dist_max:.4f}]")

    param_distributions = {
        'n_clusters': list(range(k_range_min, k_range_max + 1)),
        'threshold': threshold_range,
    }

    def model_builder(X, params, random_state):
        model = Birch(
            n_clusters=params['n_clusters'],
            threshold=params['threshold']
        )
        labels = model.fit_predict(X)
        n_clusters = params['n_clusters']
        return labels, n_clusters, {}

    result = random_parameter_search(
        X, param_distributions, model_builder, n_iter=n_random_samples, metric=metric, random_state=random_state
    )
    return {k: v for k, v in result.items() if k not in ['best_score']}


def find_optimal_optics_params(
    X: np.ndarray,
    min_samples_options: list = None,
    max_eps_range: tuple = None,
    cluster_method_options: list = None,
    n_random_samples: int = 40,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal OPTICS parameters (min_samples, max_eps, cluster_method).

    Args:
        X: Input data
        min_samples_options: List of min_samples values
        max_eps_range: Tuple (min, max) for max_eps (auto-estimated if None)
        cluster_method_options: List of cluster methods (default: ['xi', 'dbscan'])
        n_random_samples: Number of random samples
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    from sklearn.cluster import OPTICS

    if min_samples_options is None:
        min_samples_options = [3, 5, 7, 10, 15, 20]

    if max_eps_range is None:
        dist_min, dist_max = estimate_distance_range(X, k=10)
        max_eps_range = (dist_max * 0.5, dist_max * 2.0)

    if cluster_method_options is None:
        cluster_method_options = ['xi', 'dbscan']

    param_distributions = {
        'min_samples': min_samples_options,
        'max_eps': max_eps_range,
        'cluster_method': cluster_method_options,
    }

    def model_builder(X, params, random_state):
        model = OPTICS(
            min_samples=params['min_samples'],
            max_eps=params['max_eps'],
            cluster_method=params['cluster_method']
        )
        labels = model.fit_predict(X)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        return labels, n_clusters, {}

    result = random_parameter_search(
        X, param_distributions, model_builder, n_iter=n_random_samples, metric=metric, random_state=random_state
    )
    return {k: v for k, v in result.items() if k not in ['best_score']}


def find_optimal_meanshift_params(
    X: np.ndarray,
    bandwidth_range: tuple = None,
    n_random_samples: int = 20,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal Mean Shift parameters (bandwidth).

    Args:
        X: Input data
        bandwidth_range: Tuple (min, max) for bandwidth (auto-estimated if None)
        n_random_samples: Number of random samples
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    from sklearn.cluster import MeanShift, estimate_bandwidth

    # Auto-estimate bandwidth range
    if bandwidth_range is None:
        base_bandwidth = estimate_bandwidth(X, quantile=0.2, n_samples=min(500, len(X)))
        if base_bandwidth == 0:
            base_bandwidth = 1.0
        bandwidth_range = (base_bandwidth * 0.5, base_bandwidth * 1.5)
        logger.info(f"Auto-estimated bandwidth range: [{bandwidth_range[0]:.4f}, {bandwidth_range[1]:.4f}]")

    param_distributions = {
        'bandwidth': bandwidth_range,
    }

    def model_builder(X, params, random_state):
        model = MeanShift(bandwidth=params['bandwidth'])
        labels = model.fit_predict(X)
        n_clusters = len(set(labels))

        # Penalize extreme cluster counts
        evaluator_temp = ClusteringEvaluator(X, labels)
        if metric == "silhouette":
            base_score = evaluator_temp.silhouette_coefficient() if n_clusters >= 2 else -1.0
        else:
            base_score = 0.0

        penalized_score = penalize_extreme_clusters(base_score, n_clusters, min_k=2, max_k=15)

        return labels, n_clusters, {'penalized_score': penalized_score}

    result = random_parameter_search(
        X, param_distributions, model_builder, n_iter=n_random_samples, metric=metric, random_state=random_state
    )
    return {k: v for k, v in result.items() if k not in ['best_score']}


def find_optimal_affinity_propagation_params(
    X: np.ndarray,
    damping_range: tuple = (0.5, 0.95),
    preference_percentiles: list = None,
    n_random_samples: int = 30,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal Affinity Propagation parameters (damping and preference).

    Args:
        X: Input data
        damping_range: Tuple (min, max) for damping
        preference_percentiles: List of percentiles for preference calculation
        n_random_samples: Number of random samples
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    from sklearn.cluster import AffinityPropagation
    from sklearn.metrics import euclidean_distances

    # Calculate similarity matrix
    S = -euclidean_distances(X, squared=True)

    # Get preference values from percentiles
    if preference_percentiles is None:
        preference_percentiles = [5, 25, 50, 75, 95]

    preference_values = [np.percentile(S, p) for p in preference_percentiles]

    param_distributions = {
        'damping': damping_range,
        'preference': preference_values,
    }

    def model_builder(X, params, random_state):
        model = AffinityPropagation(
            damping=params['damping'],
            preference=params['preference'],
            random_state=random_state,
            max_iter=200
        )
        labels = model.fit_predict(X)
        n_clusters = len(set(labels))

        # Penalize extreme cluster counts
        evaluator_temp = ClusteringEvaluator(X, labels)
        if metric == "silhouette":
            base_score = evaluator_temp.silhouette_coefficient() if n_clusters >= 2 else -1.0
        else:
            base_score = 0.0

        penalized_score = penalize_extreme_clusters(base_score, n_clusters, min_k=2, max_k=15)

        return labels, n_clusters, {'penalized_score': penalized_score}

    result = random_parameter_search(
        X, param_distributions, model_builder, n_iter=n_random_samples, metric=metric, random_state=random_state
    )
    return {k: v for k, v in result.items() if k not in ['best_score']}


def find_optimal_autoencoder_kmeans_params(
    X: np.ndarray,
    k_range_min: int = 2,
    k_range_max: int = 10,
    encoding_dim_options: list = None,
    learning_rate_range: tuple = (0.0001, 0.01),
    n_trials: int = 25,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal Autoencoder+KMeans parameters using Optuna.

    Args:
        X: Input data
        k_range_min: Minimum number of clusters
        k_range_max: Maximum number of clusters
        encoding_dim_options: List of encoding dimensions
        learning_rate_range: Tuple (min, max) for learning rate (log-uniform)
        n_trials: Number of Optuna trials
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    # Lazy import
    try:
        from src.models.deep_clustering import AutoencoderKMeans
    except ImportError:
        logger.error("Deep clustering models not available")
        return {'n_clusters': k_range_min, 'encoding_dim': 10, 'learning_rate': 0.001}

    if encoding_dim_options is None:
        encoding_dim_options = [5, 10, 15, 20, 30]

    param_space = {
        'n_clusters': {'type': 'int', 'values': (k_range_min, k_range_max)},
        'encoding_dim': {'type': 'categorical', 'values': encoding_dim_options},
        'learning_rate': {'type': 'loguniform', 'values': learning_rate_range},
    }

    def model_builder(X, params, random_state):
        model = AutoencoderKMeans(
            n_clusters=params['n_clusters'],
            encoding_dim=params['encoding_dim'],
            learning_rate=params['learning_rate'],
            pretrain_epochs=50,  # Reduced for tuning speed
            batch_size=256,
            random_state=random_state,
            device='auto'
        )
        labels = model.fit(X)
        n_clusters = params['n_clusters']
        return labels, n_clusters, {}

    result = optuna_parameter_search(
        X, param_space, model_builder, n_trials=n_trials, metric=metric, random_state=random_state
    )
    return {k: v for k, v in result.items() if k not in ['best_score']}


def find_optimal_dec_params(
    X: np.ndarray,
    k_range_min: int = 2,
    k_range_max: int = 10,
    encoding_dim_options: list = None,
    learning_rate_range: tuple = (0.0001, 0.01),
    update_interval_range: tuple = (100, 200),
    n_trials: int = 20,
    metric: str = "silhouette",
    random_state: int = 42,
) -> Dict[str, any]:
    """
    Find optimal DEC parameters using Optuna.

    Args:
        X: Input data
        k_range_min: Minimum number of clusters
        k_range_max: Maximum number of clusters
        encoding_dim_options: List of encoding dimensions
        learning_rate_range: Tuple (min, max) for learning rate (log-uniform)
        update_interval_range: Tuple (min, max) for update_interval
        n_trials: Number of Optuna trials
        metric: Evaluation metric
        random_state: Random seed

    Returns:
        Dictionary with optimal parameters
    """
    # Lazy import
    try:
        from src.models.deep_clustering import DEC
    except ImportError:
        logger.error("Deep clustering models not available")
        return {'n_clusters': k_range_min, 'encoding_dim': 10, 'learning_rate': 0.001, 'update_interval': 140}

    if encoding_dim_options is None:
        encoding_dim_options = [10, 20]

    param_space = {
        'n_clusters': {'type': 'int', 'values': (k_range_min, k_range_max)},
        'encoding_dim': {'type': 'categorical', 'values': encoding_dim_options},
        'learning_rate': {'type': 'loguniform', 'values': learning_rate_range},
        'update_interval': {'type': 'int', 'values': update_interval_range},
    }

    def model_builder(X, params, random_state):
        model = DEC(
            n_clusters=params['n_clusters'],
            encoding_dim=params['encoding_dim'],
            learning_rate=params['learning_rate'],
            update_interval=params['update_interval'],
            pretrain_epochs=50,  # Reduced for tuning speed
            clustering_epochs=50,  # Reduced for tuning speed
            batch_size=256,
            random_state=random_state,
            device='auto'
        )
        labels = model.fit(X)
        n_clusters = params['n_clusters']
        return labels, n_clusters, {}

    result = optuna_parameter_search(
        X, param_space, model_builder, n_trials=n_trials, metric=metric, random_state=random_state
    )
    return {k: v for k, v in result.items() if k not in ['best_score']}
