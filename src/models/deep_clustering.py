"""Deep learning-based clustering algorithms using PyTorch."""

import logging
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from src.models.clustering import ClusteringModel

logger = logging.getLogger(__name__)


class Autoencoder(nn.Module):
    """Basic Autoencoder architecture for dimensionality reduction."""

    def __init__(
        self,
        input_dim: int,
        encoding_dim: int = 10,
        hidden_dims: Optional[list[int]] = None,
    ):
        """
        Initialize Autoencoder.

        Args:
            input_dim: Input feature dimension
            encoding_dim: Encoding (bottleneck) dimension
            hidden_dims: List of hidden layer dimensions. If None, uses [500, 500, 2000]
        """
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [500, 500, 2000]

        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU(),
                ]
            )
            prev_dim = hidden_dim
        encoder_layers.append(nn.Linear(prev_dim, encoding_dim))

        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder
        decoder_layers = []
        prev_dim = encoding_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU(),
                ]
            )
            prev_dim = hidden_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))

        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through autoencoder.

        Args:
            x: Input tensor

        Returns:
            Tuple of (encoded, decoded) tensors
        """
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input to latent representation.

        Args:
            x: Input tensor

        Returns:
            Encoded tensor
        """
        return self.encoder(x)


class AutoencoderKMeans(ClusteringModel):
    """Autoencoder + K-Means clustering.

    First trains an autoencoder to learn low-dimensional representations,
    then applies K-Means clustering in the latent space.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        encoding_dim: int = 10,
        hidden_dims: Optional[list[int]] = None,
        pretrain_epochs: int = 100,
        batch_size: int = 256,
        learning_rate: float = 0.001,
        random_state: int = 42,
        device: Optional[str] = None,
        **kwargs: Any,
    ):
        """
        Initialize Autoencoder + K-Means.

        Args:
            n_clusters: Number of clusters
            encoding_dim: Dimension of latent space
            hidden_dims: Hidden layer dimensions
            pretrain_epochs: Number of epochs for pretraining autoencoder
            batch_size: Batch size for training
            learning_rate: Learning rate
            random_state: Random seed
            device: Device to use ('cuda' or 'cpu'). If None, auto-detects.
            **kwargs: Additional arguments
        """
        super().__init__(
            "autoencoder_kmeans",
            n_clusters=n_clusters,
            encoding_dim=encoding_dim,
            pretrain_epochs=pretrain_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            random_state=random_state,
            **kwargs,
        )

        self.n_clusters = n_clusters
        self.encoding_dim = encoding_dim
        self.hidden_dims = hidden_dims
        self.pretrain_epochs = pretrain_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.random_state = random_state

        # Set device
        if device is None or device == 'auto':
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Set random seeds
        torch.manual_seed(random_state)
        np.random.seed(random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(random_state)

        self.autoencoder: Optional[Autoencoder] = None
        self.kmeans: Optional[KMeans] = None

        logger.info(f"Using device: {self.device}")

    def _pretrain_autoencoder(self, X: np.ndarray) -> None:
        """
        Pretrain autoencoder using reconstruction loss.

        Args:
            X: Input data
        """
        logger.info("Pretraining autoencoder...")

        # Create autoencoder
        input_dim = X.shape[1]
        self.autoencoder = Autoencoder(input_dim, self.encoding_dim, self.hidden_dims).to(
            self.device
        )

        # Prepare data
        X_tensor = torch.FloatTensor(X).to(self.device)
        dataset = TensorDataset(X_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Optimizer
        optimizer = Adam(self.autoencoder.parameters(), lr=self.learning_rate)

        # Training loop
        self.autoencoder.train()
        for epoch in range(self.pretrain_epochs):
            total_loss = 0.0
            for (batch,) in dataloader:
                optimizer.zero_grad()
                _, reconstructed = self.autoencoder(batch)
                loss = F.mse_loss(reconstructed, batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / len(dataloader)
                logger.info(f"Epoch [{epoch + 1}/{self.pretrain_epochs}], Loss: {avg_loss:.4f}")

        logger.info("Autoencoder pretraining completed")

    def fit(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the model and return cluster labels.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Cluster labels
        """
        # Pretrain autoencoder
        self._pretrain_autoencoder(X)

        # Extract features
        self.autoencoder.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            features = self.autoencoder.encode(X_tensor).cpu().numpy()

        # Apply K-Means on encoded features
        logger.info("Applying K-Means on encoded features...")
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
        )
        labels = self.kmeans.fit_predict(features)

        return labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Cluster labels
        """
        if self.autoencoder is None or self.kmeans is None:
            raise ValueError("Model must be fitted before predicting")

        # Extract features
        self.autoencoder.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            features = self.autoencoder.encode(X_tensor).cpu().numpy()

        # Predict using K-Means
        return self.kmeans.predict(features)

    def get_cluster_centers(self) -> Optional[np.ndarray]:
        """
        Get cluster centers.

        Returns:
            Cluster centers in original space (decoded), or None if not fitted
        """
        if self.kmeans is None or self.autoencoder is None:
            return None

        # Get latent space cluster centers
        latent_centers = self.kmeans.cluster_centers_

        # Decode them back to original space for evaluation
        self.autoencoder.eval()
        with torch.no_grad():
            latent_tensor = torch.FloatTensor(latent_centers).to(self.device)
            decoded_centers = self.autoencoder.decoder(latent_tensor).cpu().numpy()

        return decoded_centers


class ClusteringLayer(nn.Module):
    """Clustering layer for DEC that computes soft assignments."""

    def __init__(self, n_clusters: int, embedding_dim: int, alpha: float = 1.0):
        """
        Initialize clustering layer.

        Args:
            n_clusters: Number of clusters
            embedding_dim: Dimension of embeddings
            alpha: Degrees of freedom for Student's t-distribution
        """
        super().__init__()
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.clusters = nn.Parameter(torch.Tensor(n_clusters, embedding_dim))
        nn.init.xavier_uniform_(self.clusters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute soft cluster assignments using Student's t-distribution.

        Args:
            x: Input embeddings

        Returns:
            Soft assignments
        """
        # Compute squared distances
        q = 1.0 / (
            1.0
            + torch.sum((x.unsqueeze(1) - self.clusters) ** 2, dim=2) / self.alpha
        )
        q = q ** ((self.alpha + 1.0) / 2.0)
        q = q / torch.sum(q, dim=1, keepdim=True)
        return q


class DEC(ClusteringModel):
    """Deep Embedded Clustering (DEC).

    Jointly optimizes cluster assignments and feature representations.
    Based on: Xie et al. "Unsupervised Deep Embedding for Clustering Analysis" (2016)
    """

    def __init__(
        self,
        n_clusters: int = 3,
        encoding_dim: int = 10,
        hidden_dims: Optional[list[int]] = None,
        pretrain_epochs: int = 100,
        clustering_epochs: int = 100,
        batch_size: int = 256,
        learning_rate: float = 0.001,
        update_interval: int = 140,
        tol: float = 1e-3,
        random_state: int = 42,
        device: Optional[str] = None,
        **kwargs: Any,
    ):
        """
        Initialize DEC.

        Args:
            n_clusters: Number of clusters
            encoding_dim: Dimension of latent space
            hidden_dims: Hidden layer dimensions
            pretrain_epochs: Number of epochs for pretraining autoencoder
            clustering_epochs: Number of epochs for clustering
            batch_size: Batch size for training
            learning_rate: Learning rate
            update_interval: Update interval for target distribution
            tol: Tolerance for stopping criterion
            random_state: Random seed
            device: Device to use ('cuda' or 'cpu'). If None, auto-detects.
            **kwargs: Additional arguments
        """
        super().__init__(
            "dec",
            n_clusters=n_clusters,
            encoding_dim=encoding_dim,
            pretrain_epochs=pretrain_epochs,
            clustering_epochs=clustering_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            random_state=random_state,
            **kwargs,
        )

        self.n_clusters = n_clusters
        self.encoding_dim = encoding_dim
        self.hidden_dims = hidden_dims
        self.pretrain_epochs = pretrain_epochs
        self.clustering_epochs = clustering_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.update_interval = update_interval
        self.tol = tol
        self.random_state = random_state

        # Set device
        if device is None or device == 'auto':
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Set random seeds
        torch.manual_seed(random_state)
        np.random.seed(random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(random_state)

        self.autoencoder: Optional[Autoencoder] = None
        self.clustering_layer: Optional[ClusteringLayer] = None

        logger.info(f"Using device: {self.device}")

    def _pretrain_autoencoder(self, X: np.ndarray) -> None:
        """
        Pretrain autoencoder using reconstruction loss.

        Args:
            X: Input data
        """
        logger.info("Pretraining autoencoder for DEC...")

        # Create autoencoder
        input_dim = X.shape[1]
        self.autoencoder = Autoencoder(input_dim, self.encoding_dim, self.hidden_dims).to(
            self.device
        )

        # Prepare data
        X_tensor = torch.FloatTensor(X).to(self.device)
        dataset = TensorDataset(X_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Optimizer
        optimizer = Adam(self.autoencoder.parameters(), lr=self.learning_rate)

        # Training loop
        self.autoencoder.train()
        for epoch in range(self.pretrain_epochs):
            total_loss = 0.0
            for (batch,) in dataloader:
                optimizer.zero_grad()
                _, reconstructed = self.autoencoder(batch)
                loss = F.mse_loss(reconstructed, batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / len(dataloader)
                logger.info(f"Pretrain Epoch [{epoch + 1}/{self.pretrain_epochs}], Loss: {avg_loss:.4f}")

        logger.info("Autoencoder pretraining completed")

    def _initialize_cluster_centers(self, X: np.ndarray) -> None:
        """
        Initialize cluster centers using K-Means.

        Args:
            X: Input data
        """
        logger.info("Initializing cluster centers with K-Means...")

        # Extract features
        self.autoencoder.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            features = self.autoencoder.encode(X_tensor).cpu().numpy()

        # Initialize with K-Means
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=20)
        kmeans.fit(features)

        # Set cluster centers
        self.clustering_layer = ClusteringLayer(
            self.n_clusters, self.encoding_dim
        ).to(self.device)
        self.clustering_layer.clusters.data = torch.FloatTensor(
            kmeans.cluster_centers_
        ).to(self.device)

    @staticmethod
    def target_distribution(q: torch.Tensor) -> torch.Tensor:
        """
        Compute target distribution P from soft assignments Q.

        Args:
            q: Soft assignments

        Returns:
            Target distribution
        """
        weight = q**2 / q.sum(0)
        p = weight / weight.sum(1, keepdim=True)
        return p

    def fit(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the model and return cluster labels.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Cluster labels
        """
        # Pretrain autoencoder
        self._pretrain_autoencoder(X)

        # Initialize cluster centers
        self._initialize_cluster_centers(X)

        # Prepare data
        X_tensor = torch.FloatTensor(X).to(self.device)
        dataset = TensorDataset(X_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        # Optimizer
        optimizer = Adam(
            list(self.autoencoder.parameters()) + list(self.clustering_layer.parameters()),
            lr=self.learning_rate,
        )

        # Clustering loop
        logger.info("Starting DEC clustering...")
        self.autoencoder.train()
        self.clustering_layer.train()

        for epoch in range(self.clustering_epochs):
            # Update target distribution
            if epoch % self.update_interval == 0:
                # Compute current assignments
                self.autoencoder.eval()
                self.clustering_layer.eval()
                q_list = []
                with torch.no_grad():
                    for (batch,) in dataloader:
                        features = self.autoencoder.encode(batch)
                        q = self.clustering_layer(features)
                        q_list.append(q.cpu())
                q_tensor = torch.cat(q_list, dim=0)

                # Compute target distribution
                p_tensor = self.target_distribution(q_tensor).to(self.device)

                # Check convergence
                pred_labels = q_tensor.argmax(1).numpy()
                if epoch > 0:
                    delta_label = (
                        np.sum(pred_labels != prev_labels).astype(float)
                        / pred_labels.shape[0]
                    )
                    logger.info(
                        f"Epoch [{epoch}/{self.clustering_epochs}], "
                        f"Label change: {delta_label:.4f}"
                    )
                    if delta_label < self.tol:
                        logger.info(f"Converged at epoch {epoch}")
                        break
                prev_labels = pred_labels

                self.autoencoder.train()
                self.clustering_layer.train()

            # Training
            total_loss = 0.0
            batch_idx = 0
            for (batch,) in dataloader:
                if epoch % self.update_interval != 0 and epoch > 0:
                    # Get target for this batch
                    idx_start = batch_idx * self.batch_size
                    idx_end = min(idx_start + self.batch_size, len(X))
                    p_batch = p_tensor[idx_start:idx_end]

                    optimizer.zero_grad()
                    features = self.autoencoder.encode(batch)
                    q = self.clustering_layer(features)
                    loss = F.kl_div(q.log(), p_batch, reduction="batchmean")
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

                batch_idx += 1

            if epoch % 10 == 0 and epoch > 0:
                avg_loss = total_loss / len(dataloader) if total_loss > 0 else 0
                logger.info(
                    f"Clustering Epoch [{epoch}/{self.clustering_epochs}], "
                    f"Loss: {avg_loss:.4f}"
                )

        logger.info("DEC clustering completed")

        # Get final labels
        return pred_labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Cluster labels
        """
        if self.autoencoder is None or self.clustering_layer is None:
            raise ValueError("Model must be fitted before predicting")

        self.autoencoder.eval()
        self.clustering_layer.eval()

        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            features = self.autoencoder.encode(X_tensor)
            q = self.clustering_layer(features)
            labels = q.argmax(1).cpu().numpy()

        return labels

    def get_cluster_centers(self) -> Optional[np.ndarray]:
        """
        Get cluster centers.

        Returns:
            Cluster centers in original space (decoded), or None if not fitted
        """
        if self.clustering_layer is None or self.autoencoder is None:
            return None

        # Get latent space cluster centers
        latent_centers = self.clustering_layer.clusters.data

        # Decode them back to original space for evaluation
        self.autoencoder.eval()
        with torch.no_grad():
            decoded_centers = self.autoencoder.decoder(latent_centers).cpu().numpy()

        return decoded_centers
