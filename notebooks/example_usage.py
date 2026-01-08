"""
Example usage of the clustering workflow.

This script demonstrates how to use the clustering framework programmatically.
You can also run the workflow via CLI using `python main.py` or `make run`.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from omegaconf import OmegaConf

from src.data.investigation import DataInvestigator
from src.data.loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.models.clustering import create_clustering_model
from src.models.evaluation import ClusteringEvaluator, find_optimal_k
from src.visualization.plots import ClusterVisualizer


def main():
    """Run example clustering workflow."""

    # =============================================================================
    # 1. LOAD DATA
    # =============================================================================
    print("=" * 80)
    print("STEP 1: LOADING DATA")
    print("=" * 80)

    loader = DataLoader("data/raw/crime_data.csv")
    df = loader.load()

    print(f"Loaded data shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())

    # =============================================================================
    # 2. INVESTIGATE DATA
    # =============================================================================
    print("\n" + "=" * 80)
    print("STEP 2: DATA INVESTIGATION")
    print("=" * 80)

    investigator = DataInvestigator(df)

    # Get basic info
    info = investigator.get_basic_info()
    print(f"Number of samples: {info['n_rows']}")
    print(f"Number of features: {info['n_columns']}")
    print(f"Numerical columns: {info['numerical_columns']}")
    print(f"Categorical columns: {info['categorical_columns']}")

    # Check missing values
    missing_stats = investigator.check_missing_values()

    # Get statistics
    num_stats, cat_stats = investigator.get_descriptive_statistics()
    print(f"\nNumerical statistics:")
    print(num_stats)

    # Detect outliers
    outliers = investigator.detect_outliers()
    print(f"\nOutliers detected: {outliers}")

    # =============================================================================
    # 3. PREPROCESS DATA
    # =============================================================================
    print("\n" + "=" * 80)
    print("STEP 3: PREPROCESSING")
    print("=" * 80)

    # Remove the first column if it's an index or label column
    if "crime$cluster" in df.columns:
        df = df.drop(columns=["crime$cluster"])

    preprocessor = DataPreprocessor(df)

    # Run preprocessing pipeline
    processed_df = preprocessor.preprocess_pipeline(
        handle_missing=True,
        remove_outliers=False,
        encode_categorical=True,
        scale_features=True,
        remove_low_variance=False,
        scaling_method="standard",
    )

    print(f"Processed data shape: {processed_df.shape}")
    print(f"Feature names: {list(processed_df.columns)}")

    # =============================================================================
    # 4. CLUSTERING
    # =============================================================================
    print("\n" + "=" * 80)
    print("STEP 4: CLUSTERING")
    print("=" * 80)

    X = processed_df.values

    # Find optimal k
    print("Finding optimal number of clusters...")
    optimal_k = find_optimal_k(X, range(2, 8), method="silhouette", random_state=42)
    print(f"Optimal k: {optimal_k}")

    # Try different algorithms
    algorithms = [
        ("K-Means", "kmeans", {"n_clusters": optimal_k, "random_state": 42}),
        ("Hierarchical", "hierarchical", {"n_clusters": optimal_k, "metric": "euclidean"}),
        ("Gaussian Mixture", "gaussian_mixture", {"n_components": optimal_k, "random_state": 42}),
    ]

    results = {}

    for name, algo, params in algorithms:
        print(f"\n--- {name} ---")
        model = create_clustering_model(algo, **params)
        labels = model.fit(X)

        # Evaluate
        evaluator = ClusteringEvaluator(X, labels)
        cluster_centers = model.get_cluster_centers()
        metrics = evaluator.evaluate_all(cluster_centers)

        results[name] = {
            "labels": labels,
            "metrics": metrics,
            "model": model,
        }

        print(f"Silhouette Score: {metrics['silhouette_score']:.4f}")
        print(f"Davies-Bouldin Index: {metrics['davies_bouldin_index']:.4f}")
        print(f"Calinski-Harabasz Score: {metrics['calinski_harabasz_score']:.4f}")

    # =============================================================================
    # 5. COMPARE RESULTS
    # =============================================================================
    print("\n" + "=" * 80)
    print("STEP 5: COMPARISON")
    print("=" * 80)

    comparison_df = pd.DataFrame({
        name: data["metrics"]
        for name, data in results.items()
    }).T

    print("\nComparison of algorithms:")
    print(comparison_df[["n_clusters", "silhouette_score", "davies_bouldin_index", "calinski_harabasz_score"]])

    # Find best algorithm (highest silhouette score)
    best_algo = max(results.items(), key=lambda x: x[1]["metrics"]["silhouette_score"])
    print(f"\nBest algorithm: {best_algo[0]}")

    # =============================================================================
    # 6. VISUALIZE BEST RESULT
    # =============================================================================
    print("\n" + "=" * 80)
    print("STEP 6: VISUALIZATION")
    print("=" * 80)

    best_labels = best_algo[1]["labels"]
    feature_names = list(processed_df.columns)

    visualizer = ClusterVisualizer(X, best_labels, feature_names, random_state=42)

    # Create output directory
    output_dir = "notebooks/example_output"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Generate plots
    print("Generating visualizations...")
    visualizer.plot_2d_scatter(method="pca", output_path=f"{output_dir}/clusters_2d_pca.png")
    visualizer.plot_2d_scatter(method="tsne", output_path=f"{output_dir}/clusters_2d_tsne.png")
    visualizer.plot_cluster_sizes(output_path=f"{output_dir}/cluster_sizes.png")
    visualizer.plot_cluster_profiles(output_path=f"{output_dir}/cluster_profiles.png")

    # Get silhouette samples
    evaluator = ClusteringEvaluator(X, best_labels)
    silhouette_samples = evaluator.silhouette_samples_scores()
    visualizer.plot_silhouette_analysis(silhouette_samples, output_path=f"{output_dir}/silhouette_analysis.png")

    print(f"\nVisualizations saved to: {output_dir}")

    # =============================================================================
    # SUMMARY
    # =============================================================================
    print("\n" + "=" * 80)
    print("WORKFLOW COMPLETED")
    print("=" * 80)
    print(f"Best algorithm: {best_algo[0]}")
    print(f"Number of clusters: {best_algo[1]['metrics']['n_clusters']}")
    print(f"Silhouette Score: {best_algo[1]['metrics']['silhouette_score']:.4f}")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
