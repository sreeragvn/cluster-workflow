"""Feature engineering module for dimensionality reduction and feature selection."""

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.manifold import TSNE


logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Engineer features for clustering."""

    def __init__(self, df: pd.DataFrame):
        """
        Initialize the feature engineer.

        Args:
            df: Input DataFrame
        """
        self.df = df.copy()
        self.original_df = df.copy()
        self.pca_model: Optional[PCA] = None
        self.selected_features: Optional[List[str]] = None

    def apply_pca(
        self, n_components: Optional[int] = None, variance_threshold: float = 0.95
    ) -> pd.DataFrame:
        """
        Apply PCA for dimensionality reduction.

        Args:
            n_components: Number of components to keep (if None, use variance_threshold)
            variance_threshold: Cumulative variance threshold to determine n_components

        Returns:
            DataFrame with PCA-transformed features
        """
        logger.info("Applying PCA for dimensionality reduction")

        if n_components is None:
            # First fit to determine optimal number of components
            pca_temp = PCA()
            pca_temp.fit(self.df)
            cumsum = np.cumsum(pca_temp.explained_variance_ratio_)
            n_components = np.argmax(cumsum >= variance_threshold) + 1
            logger.info(
                f"Determined {n_components} components for {variance_threshold*100}% variance"
            )

        self.pca_model = PCA(n_components=n_components)
        transformed = self.pca_model.fit_transform(self.df)

        # Create new DataFrame with PCA components
        pca_columns = [f"PC{i+1}" for i in range(n_components)]
        self.df = pd.DataFrame(transformed, columns=pca_columns)

        logger.info(
            f"PCA reduced dimensions from {self.original_df.shape[1]} to {self.df.shape[1]}"
        )
        logger.info(
            f"Explained variance ratio: {self.pca_model.explained_variance_ratio_.sum():.4f}"
        )

        return self.df

    def get_pca_loadings(self) -> Optional[pd.DataFrame]:
        """
        Get PCA loadings (feature contributions to components).

        Returns:
            DataFrame with PCA loadings or None if PCA not applied
        """
        if self.pca_model is None:
            logger.warning("PCA has not been applied yet")
            return None

        loadings = pd.DataFrame(
            self.pca_model.components_.T,
            columns=[f"PC{i+1}" for i in range(self.pca_model.n_components_)],
            index=self.original_df.columns,
        )

        return loadings

    def select_features_correlation(
        self, threshold: float = 0.9, target_col: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Select features by removing highly correlated ones.

        Args:
            threshold: Correlation threshold above which to remove features
            target_col: Target column to preserve (if exists)

        Returns:
            DataFrame with selected features
        """
        logger.info(f"Selecting features with correlation threshold {threshold}")

        corr_matrix = self.df.corr().abs()

        # Select upper triangle of correlation matrix
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

        # Find features with correlation greater than threshold
        to_drop = []
        for column in upper.columns:
            if column == target_col:
                continue
            if any(upper[column] > threshold):
                to_drop.append(column)

        if to_drop:
            self.df = self.df.drop(columns=to_drop)
            logger.info(f"Removed {len(to_drop)} highly correlated features: {to_drop}")
        else:
            logger.info("No highly correlated features found")

        self.selected_features = list(self.df.columns)
        return self.df

    def select_features_variance(self, n_features: int) -> pd.DataFrame:
        """
        Select top N features based on variance.

        Args:
            n_features: Number of features to select

        Returns:
            DataFrame with selected features
        """
        logger.info(f"Selecting top {n_features} features by variance")

        if n_features >= self.df.shape[1]:
            logger.warning(f"n_features ({n_features}) >= total features ({self.df.shape[1]})")
            return self.df

        variances = self.df.var().sort_values(ascending=False)
        top_features = variances.head(n_features).index.tolist()

        self.df = self.df[top_features]
        self.selected_features = top_features

        logger.info(f"Selected features: {top_features}")

        return self.df

    def create_polynomial_features(self, degree: int = 2, interaction_only: bool = True) -> pd.DataFrame:
        """
        Create polynomial and interaction features.

        Args:
            degree: Degree of polynomial features
            interaction_only: If True, only interaction features are created

        Returns:
            DataFrame with polynomial features
        """
        from sklearn.preprocessing import PolynomialFeatures

        logger.info(f"Creating polynomial features (degree={degree}, interaction_only={interaction_only})")

        poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only, include_bias=False)
        transformed = poly.fit_transform(self.df)

        # Get feature names
        feature_names = poly.get_feature_names_out(self.df.columns)

        self.df = pd.DataFrame(transformed, columns=feature_names)

        logger.info(f"Created {self.df.shape[1]} features from {self.original_df.shape[1]} original features")

        return self.df

    def create_aggregated_features(self) -> pd.DataFrame:
        """
        Create aggregated features (sum, mean, std, etc.).

        Returns:
            DataFrame with original + aggregated features
        """
        logger.info("Creating aggregated features")

        original_cols = self.df.columns.tolist()

        # Add aggregated features
        self.df["feature_sum"] = self.df[original_cols].sum(axis=1)
        self.df["feature_mean"] = self.df[original_cols].mean(axis=1)
        self.df["feature_std"] = self.df[original_cols].std(axis=1)
        self.df["feature_min"] = self.df[original_cols].min(axis=1)
        self.df["feature_max"] = self.df[original_cols].max(axis=1)
        self.df["feature_range"] = self.df["feature_max"] - self.df["feature_min"]

        logger.info(f"Added 6 aggregated features. Total features: {self.df.shape[1]}")

        return self.df

    def get_tsne_embedding(
        self, n_components: int = 2, perplexity: float = 30.0, random_state: int = 42
    ) -> np.ndarray:
        """
        Get t-SNE embedding for visualization.

        Args:
            n_components: Number of dimensions (typically 2 or 3)
            perplexity: t-SNE perplexity parameter
            random_state: Random seed for reproducibility

        Returns:
            t-SNE transformed array
        """
        logger.info(f"Computing t-SNE embedding with {n_components} components")

        tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state)
        embedding = tsne.fit_transform(self.df)

        logger.info("t-SNE embedding computed successfully")

        return embedding

    def get_umap_embedding(
        self, n_components: int = 2, n_neighbors: int = 15, random_state: int = 42
    ) -> np.ndarray:
        """
        Get UMAP embedding for visualization.

        Args:
            n_components: Number of dimensions (typically 2 or 3)
            n_neighbors: UMAP n_neighbors parameter
            random_state: Random seed for reproducibility

        Returns:
            UMAP transformed array
        """
        import umap

        logger.info(f"Computing UMAP embedding with {n_components} components")

        reducer = umap.UMAP(
            n_components=n_components, n_neighbors=n_neighbors, random_state=random_state
        )
        embedding = reducer.fit_transform(self.df)

        logger.info("UMAP embedding computed successfully")

        return embedding

    def get_processed_data(self) -> pd.DataFrame:
        """
        Get the processed DataFrame.

        Returns:
            Processed DataFrame
        """
        return self.df

    def get_feature_names(self) -> List[str]:
        """
        Get the list of feature names after engineering.

        Returns:
            List of feature names
        """
        return list(self.df.columns)
