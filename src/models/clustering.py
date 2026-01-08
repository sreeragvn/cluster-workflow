"""Clustering algorithms module."""

import logging
from typing import Any, Dict, Optional

import hdbscan
import numpy as np
import pandas as pd
from sklearn.cluster import (
    AffinityPropagation,
    AgglomerativeClustering,
    Birch,
    DBSCAN,
    KMeans,
    MeanShift,
    MiniBatchKMeans,
    OPTICS,
    SpectralClustering,
)
from sklearn.mixture import GaussianMixture


logger = logging.getLogger(__name__)


class ClusteringModel:
    """Base class for clustering models."""

    def __init__(self, algorithm: str, **kwargs: Any):
        """
        Initialize clustering model.

        Args:
            algorithm: Name of the clustering algorithm
            **kwargs: Algorithm-specific parameters
        """
        self.algorithm = algorithm
        self.params = kwargs
        self.model: Optional[Any] = None
        self.labels: Optional[np.ndarray] = None
        self.n_clusters: Optional[int] = None

    def fit(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the clustering model.

        Args:
            X: Input data

        Returns:
            Cluster labels
        """
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Args:
            X: Input data

        Returns:
            Cluster labels
        """
        raise NotImplementedError

    def get_cluster_centers(self) -> Optional[np.ndarray]:
        """
        Get cluster centers if available.

        Returns:
            Cluster centers or None
        """
        return None


class KMeansClustering(ClusteringModel):
    """K-Means clustering."""

    def __init__(self, n_clusters: int = 3, **kwargs: Any):
        """
        Initialize K-Means clustering.

        Args:
            n_clusters: Number of clusters
            **kwargs: Additional parameters for KMeans
                - init: Initialization method ('k-means++' or 'random')
                - random_state: Random seed
                - n_init: Number of initializations
                - max_iter: Maximum iterations
        """
        super().__init__("kmeans", n_clusters=n_clusters, **kwargs)
        self.model = KMeans(
            n_clusters=n_clusters,
            init=kwargs.get("init", "k-means++"),  # Default to k-means++ for better initialization
            random_state=kwargs.get("random_state", 42),
            n_init=kwargs.get("n_init", 10),
            max_iter=kwargs.get("max_iter", 300),
        )

    def fit(self, X: np.ndarray) -> np.ndarray:
        """Fit K-Means model."""
        logger.info(f"Fitting K-Means with {self.params['n_clusters']} clusters")
        self.labels = self.model.fit_predict(X)
        self.n_clusters = self.params["n_clusters"]
        logger.info(f"K-Means clustering complete. Found {self.n_clusters} clusters")
        return self.labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels."""
        return self.model.predict(X)

    def get_cluster_centers(self) -> np.ndarray:
        """Get cluster centers."""
        return self.model.cluster_centers_


class DBSCANClustering(ClusteringModel):
    """DBSCAN clustering."""

    def __init__(self, eps: float = 0.5, min_samples: int = 5, **kwargs: Any):
        """
        Initialize DBSCAN clustering.

        Args:
            eps: Maximum distance between samples
            min_samples: Minimum samples in a neighborhood
            **kwargs: Additional parameters for DBSCAN
        """
        super().__init__("dbscan", eps=eps, min_samples=min_samples, **kwargs)
        self.model = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric=kwargs.get("metric", "euclidean"),
        )

    def fit(self, X: np.ndarray) -> np.ndarray:
        """Fit DBSCAN model."""
        logger.info(
            f"Fitting DBSCAN with eps={self.params['eps']}, min_samples={self.params['min_samples']}"
        )
        self.labels = self.model.fit_predict(X)
        self.n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        n_noise = list(self.labels).count(-1)
        logger.info(
            f"DBSCAN clustering complete. Found {self.n_clusters} clusters and {n_noise} noise points"
        )
        return self.labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """DBSCAN doesn't support prediction on new data."""
        logger.warning("DBSCAN doesn't support prediction. Returning fitted labels.")
        return self.labels


class HierarchicalClustering(ClusteringModel):
    """Hierarchical (Agglomerative) clustering."""

    def __init__(
        self, n_clusters: int = 3, linkage: str = "ward", **kwargs: Any
    ):
        """
        Initialize Hierarchical clustering.

        Args:
            n_clusters: Number of clusters
            linkage: Linkage criterion ('ward', 'complete', 'average', 'single')
            **kwargs: Additional parameters
        """
        super().__init__("hierarchical", n_clusters=n_clusters, linkage=linkage, **kwargs)

        # Build model parameters, excluding None values
        model_params = {
            "n_clusters": n_clusters,
            "linkage": linkage,
        }

        # Only add metric if it's not None (ward linkage requires euclidean metric)
        metric = kwargs.get("metric")
        if metric is not None:
            model_params["metric"] = metric

        self.model = AgglomerativeClustering(**model_params)

    def fit(self, X: np.ndarray) -> np.ndarray:
        """Fit Hierarchical model."""
        logger.info(
            f"Fitting Hierarchical clustering with {self.params['n_clusters']} clusters, "
            f"linkage={self.params['linkage']}"
        )
        self.labels = self.model.fit_predict(X)
        self.n_clusters = self.params["n_clusters"]
        logger.info(f"Hierarchical clustering complete. Found {self.n_clusters} clusters")
        return self.labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Hierarchical doesn't support prediction on new data."""
        logger.warning("Hierarchical clustering doesn't support prediction. Returning fitted labels.")
        return self.labels


class GaussianMixtureClustering(ClusteringModel):
    """Gaussian Mixture Model clustering."""

    def __init__(
        self, n_components: int = 3, covariance_type: str = "full", **kwargs: Any
    ):
        """
        Initialize Gaussian Mixture Model.

        Args:
            n_components: Number of mixture components
            covariance_type: Type of covariance ('full', 'tied', 'diag', 'spherical')
            **kwargs: Additional parameters
        """
        super().__init__(
            "gaussian_mixture", n_components=n_components, covariance_type=covariance_type, **kwargs
        )
        self.model = GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            random_state=kwargs.get("random_state", 42),
            max_iter=kwargs.get("max_iter", 100),
        )

    def fit(self, X: np.ndarray) -> np.ndarray:
        """Fit Gaussian Mixture Model."""
        logger.info(
            f"Fitting Gaussian Mixture Model with {self.params['n_components']} components"
        )
        self.model.fit(X)
        self.labels = self.model.predict(X)
        self.n_clusters = self.params["n_components"]
        logger.info(f"GMM clustering complete. Found {self.n_clusters} clusters")
        return self.labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels."""
        return self.model.predict(X)

    def get_cluster_centers(self) -> np.ndarray:
        """Get mixture means as cluster centers."""
        return self.model.means_


class HDBSCANClustering(ClusteringModel):
    """HDBSCAN clustering."""

    def __init__(self, min_cluster_size: int = 5, min_samples: int = 5, **kwargs: Any):
        """
        Initialize HDBSCAN clustering.

        Args:
            min_cluster_size: Minimum cluster size
            min_samples: Minimum samples
            **kwargs: Additional parameters
        """
        super().__init__(
            "hdbscan", min_cluster_size=min_cluster_size, min_samples=min_samples, **kwargs
        )
        self.model = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=kwargs.get("metric", "euclidean"),
            cluster_selection_method=kwargs.get("cluster_selection_method", "eom"),
        )

    def fit(self, X: np.ndarray) -> np.ndarray:
        """Fit HDBSCAN model."""
        logger.info(
            f"Fitting HDBSCAN with min_cluster_size={self.params['min_cluster_size']}, "
            f"min_samples={self.params['min_samples']}"
        )
        self.labels = self.model.fit_predict(X)
        self.n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        n_noise = list(self.labels).count(-1)
        logger.info(
            f"HDBSCAN clustering complete. Found {self.n_clusters} clusters and {n_noise} noise points"
        )
        return self.labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """HDBSCAN supports approximate prediction."""
        labels, strengths = hdbscan.approximate_predict(self.model, X)
        return labels


class MeanShiftClustering(ClusteringModel):
    """Mean Shift clustering."""

    def __init__(self, bandwidth: Optional[float] = None, **kwargs: Any):
        """
        Initialize Mean Shift clustering.

        Args:
            bandwidth: Bandwidth parameter (if None, estimated automatically)
            **kwargs: Additional parameters
        """
        super().__init__("meanshift", bandwidth=bandwidth, **kwargs)
        self.model = MeanShift(
            bandwidth=bandwidth,
            bin_seeding=kwargs.get("bin_seeding", True),
        )

    def fit(self, X: np.ndarray) -> np.ndarray:
        """Fit Mean Shift model."""
        logger.info("Fitting Mean Shift clustering")
        self.labels = self.model.fit_predict(X)
        self.n_clusters = len(set(self.labels))
        logger.info(f"Mean Shift clustering complete. Found {self.n_clusters} clusters")
        return self.labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels."""
        return self.model.predict(X)

    def get_cluster_centers(self) -> np.ndarray:
        """Get cluster centers."""
        return self.model.cluster_centers_


class SpectralClusteringModel(ClusteringModel):
    """Spectral clustering."""

    def __init__(self, n_clusters: int = 3, **kwargs: Any):
        """
        Initialize Spectral clustering.

        Args:
            n_clusters: Number of clusters
            **kwargs: Additional parameters
        """
        super().__init__("spectral", n_clusters=n_clusters, **kwargs)
        self.model = SpectralClustering(
            n_clusters=n_clusters,
            random_state=kwargs.get("random_state", 42),
            affinity=kwargs.get("affinity", "rbf"),
        )

    def fit(self, X: np.ndarray) -> np.ndarray:
        """Fit Spectral clustering model."""
        logger.info(f"Fitting Spectral clustering with {self.params['n_clusters']} clusters")
        self.labels = self.model.fit_predict(X)
        self.n_clusters = self.params["n_clusters"]
        logger.info(f"Spectral clustering complete. Found {self.n_clusters} clusters")
        return self.labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Spectral doesn't support prediction on new data."""
        logger.warning("Spectral clustering doesn't support prediction. Returning fitted labels.")
        return self.labels


class OPTICSClustering(ClusteringModel):
    """OPTICS clustering (Ordering Points To Identify Clustering Structure)."""

    def __init__(
        self,
        min_samples: int = 5,
        max_eps: float = np.inf,
        metric: str = "euclidean",
        **kwargs: Any,
    ):
        """
        Initialize OPTICS clustering.

        Args:
            min_samples: Minimum number of samples in a neighborhood
            max_eps: Maximum distance between two samples (infinity means no limit)
            metric: Distance metric to use
            **kwargs: Additional parameters
        """
        super().__init__(
            "optics",
            min_samples=min_samples,
            max_eps=max_eps,
            metric=metric,
            **kwargs,
        )
        self.model = OPTICS(
            min_samples=min_samples,
            max_eps=max_eps,
            metric=metric,
            cluster_method=kwargs.get("cluster_method", "xi"),
        )

    def fit(self, X: np.ndarray) -> np.ndarray:
        """Fit OPTICS model."""
        logger.info(
            f"Fitting OPTICS with min_samples={self.params['min_samples']}, "
            f"max_eps={self.params['max_eps']}"
        )
        self.labels = self.model.fit_predict(X)
        self.n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        n_noise = list(self.labels).count(-1)
        logger.info(
            f"OPTICS clustering complete. Found {self.n_clusters} clusters and {n_noise} noise points"
        )
        return self.labels


class AffinityPropagationClustering(ClusteringModel):
    """Affinity Propagation clustering."""

    def __init__(
        self,
        damping: float = 0.5,
        max_iter: int = 200,
        convergence_iter: int = 15,
        **kwargs: Any,
    ):
        """
        Initialize Affinity Propagation clustering.

        Args:
            damping: Damping factor between 0.5 and 1
            max_iter: Maximum number of iterations
            convergence_iter: Number of iterations with no change for convergence
            **kwargs: Additional parameters
        """
        super().__init__(
            "affinity_propagation",
            damping=damping,
            max_iter=max_iter,
            convergence_iter=convergence_iter,
            **kwargs,
        )
        self.model = AffinityPropagation(
            damping=damping,
            max_iter=max_iter,
            convergence_iter=convergence_iter,
            random_state=kwargs.get("random_state", 42),
        )

    def fit(self, X: np.ndarray) -> np.ndarray:
        """Fit Affinity Propagation model."""
        logger.info(
            f"Fitting Affinity Propagation with damping={self.params['damping']}"
        )
        self.labels = self.model.fit_predict(X)
        self.n_clusters = len(set(self.labels))
        logger.info(
            f"Affinity Propagation clustering complete. Found {self.n_clusters} clusters"
        )
        return self.labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels."""
        return self.model.predict(X)

    def get_cluster_centers(self) -> np.ndarray:
        """Get cluster centers (exemplars)."""
        return self.model.cluster_centers_


class BirchClustering(ClusteringModel):
    """BIRCH clustering (Balanced Iterative Reducing and Clustering using Hierarchies)."""

    def __init__(
        self,
        n_clusters: int = 3,
        threshold: float = 0.5,
        branching_factor: int = 50,
        **kwargs: Any,
    ):
        """
        Initialize BIRCH clustering.

        Args:
            n_clusters: Number of clusters (None for automatic)
            threshold: Radius of subcluster
            branching_factor: Maximum number of CF subclusters in each node
            **kwargs: Additional parameters
        """
        super().__init__(
            "birch",
            n_clusters=n_clusters,
            threshold=threshold,
            branching_factor=branching_factor,
            **kwargs,
        )
        self.model = Birch(
            n_clusters=n_clusters,
            threshold=threshold,
            branching_factor=branching_factor,
        )

    def fit(self, X: np.ndarray) -> np.ndarray:
        """Fit BIRCH model."""
        logger.info(
            f"Fitting BIRCH with n_clusters={self.params['n_clusters']}, "
            f"threshold={self.params['threshold']}"
        )
        self.labels = self.model.fit_predict(X)
        self.n_clusters = len(set(self.labels))
        logger.info(f"BIRCH clustering complete. Found {self.n_clusters} clusters")
        return self.labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels."""
        return self.model.predict(X)

    def get_cluster_centers(self) -> np.ndarray:
        """Get cluster centers."""
        return self.model.subcluster_centers_


class MiniBatchKMeansClustering(ClusteringModel):
    """Mini-Batch K-Means clustering (faster variant of K-Means)."""

    def __init__(
        self,
        n_clusters: int = 3,
        batch_size: int = 100,
        max_iter: int = 100,
        **kwargs: Any,
    ):
        """
        Initialize Mini-Batch K-Means clustering.

        Args:
            n_clusters: Number of clusters
            batch_size: Size of mini-batches
            max_iter: Maximum number of iterations
            **kwargs: Additional parameters
        """
        super().__init__(
            "minibatch_kmeans",
            n_clusters=n_clusters,
            batch_size=batch_size,
            max_iter=max_iter,
            **kwargs,
        )
        self.model = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=batch_size,
            max_iter=max_iter,
            random_state=kwargs.get("random_state", 42),
            n_init=kwargs.get("n_init", 3),
        )

    def fit(self, X: np.ndarray) -> np.ndarray:
        """Fit Mini-Batch K-Means model."""
        logger.info(
            f"Fitting Mini-Batch K-Means with {self.params['n_clusters']} clusters, "
            f"batch_size={self.params['batch_size']}"
        )
        self.labels = self.model.fit_predict(X)
        self.n_clusters = self.params["n_clusters"]
        logger.info(
            f"Mini-Batch K-Means clustering complete. Found {self.n_clusters} clusters"
        )
        return self.labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels."""
        return self.model.predict(X)

    def get_cluster_centers(self) -> np.ndarray:
        """Get cluster centers."""
        return self.model.cluster_centers_


def create_clustering_model(algorithm: str, **kwargs: Any) -> ClusteringModel:
    """
    Factory function to create clustering models.

    Args:
        algorithm: Name of the clustering algorithm
        **kwargs: Algorithm-specific parameters

    Returns:
        Clustering model instance

    Raises:
        ValueError: If algorithm is not supported
    """
    # Import deep learning models (lazy import to avoid requiring PyTorch for traditional methods)
    try:
        from src.models.deep_clustering import AutoencoderKMeans, DEC

        deep_learning_available = True
    except ImportError:
        deep_learning_available = False
        logger.warning("PyTorch not available. Deep learning clustering methods will not work.")

    algorithms = {
        "kmeans": KMeansClustering,
        "dbscan": DBSCANClustering,
        "hierarchical": HierarchicalClustering,
        "gaussian_mixture": GaussianMixtureClustering,
        "hdbscan": HDBSCANClustering,
        "meanshift": MeanShiftClustering,
        "spectral": SpectralClusteringModel,
        "optics": OPTICSClustering,
        "affinity_propagation": AffinityPropagationClustering,
        "birch": BirchClustering,
        "minibatch_kmeans": MiniBatchKMeansClustering,
    }

    # Add deep learning methods if available
    if deep_learning_available:
        algorithms["autoencoder_kmeans"] = AutoencoderKMeans
        algorithms["dec"] = DEC

    if algorithm not in algorithms:
        raise ValueError(
            f"Unknown algorithm: {algorithm}. Available: {list(algorithms.keys())}"
        )

    return algorithms[algorithm](**kwargs)
