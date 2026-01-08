"""Main entry point for clustering workflow."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import click
import hydra
import mlflow
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from rich.panel import Panel
from rich.table import Table

from src.data.investigation import DataInvestigator
from src.data.loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.features.engineering import FeatureEngineer
from src.models.clustering import create_clustering_model
from src.models.evaluation import ClusteringEvaluator, find_optimal_k, find_optimal_dbscan_params
from src.utils.config import config_to_dict, save_config
from src.utils.logger import setup_logger, get_console
from src.visualization.plots import ClusterVisualizer


logger = logging.getLogger(__name__)
console = get_console()


class ClusteringWorkflow:
    """Main clustering workflow orchestrator."""

    def __init__(self, cfg: DictConfig):
        """
        Initialize the workflow.

        Args:
            cfg: Hydra configuration
        """
        self.cfg = cfg
        self.run_id: Optional[str] = None
        self.experiment_dir: Optional[Path] = None

        # Data containers
        self.raw_data: Optional[pd.DataFrame] = None
        self.processed_data: Optional[pd.DataFrame] = None
        self.feature_data: Optional[pd.DataFrame] = None
        self.labels: Optional[np.ndarray] = None
        self.model = None

    def setup_experiment(self) -> None:
        """Set up MLflow experiment and directories."""
        # Set random seeds for reproducibility
        np.random.seed(self.cfg.seed)

        # Set up MLflow
        mlflow.set_tracking_uri(self.cfg.experiment.tracking_uri)
        mlflow.set_experiment(self.cfg.experiment.name)

        # Generate run name if not provided
        if self.cfg.experiment.run_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"{self.cfg.clustering.algorithm}_{timestamp}"
        else:
            run_name = self.cfg.experiment.run_name

        # Start MLflow run
        mlflow.start_run(run_name=run_name)
        self.run_id = mlflow.active_run().info.run_id

        logger.info(f"Started MLflow run: {run_name} (ID: {self.run_id})")

        # Create experiment directory
        self.experiment_dir = Path(self.cfg.paths.results_dir) / run_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

        # Save configuration
        save_config(self.cfg, self.experiment_dir)
        mlflow.log_artifact(str(self.experiment_dir / "config.yaml"))

        # Log configuration parameters
        config_dict = config_to_dict(self.cfg)
        mlflow.log_params(
            {
                "algorithm": self.cfg.clustering.algorithm,
                "seed": self.cfg.seed,
                "preprocessing.scale_features": self.cfg.preprocessing.scale_features,
                "preprocessing.scaling_method": self.cfg.preprocessing.scaling_method,
            }
        )

    def load_data(self) -> pd.DataFrame:
        """Load data from file."""
        console.print(Panel.fit(
            "[bold cyan]STEP 1: DATA LOADING[/bold cyan]",
            border_style="cyan"
        ))

        loader = DataLoader(self.cfg.data.data_path)
        self.raw_data = loader.load()

        # Exclude specified columns
        if self.cfg.data.exclude_columns:
            logger.info(f"Excluding columns: {self.cfg.data.exclude_columns}")
            self.raw_data = self.raw_data.drop(columns=self.cfg.data.exclude_columns, errors="ignore")

        # Save raw data info to MLflow
        mlflow.log_param("n_samples", len(self.raw_data))
        mlflow.log_param("n_features", len(self.raw_data.columns))

        console.print(f"[green]✓[/green] Loaded [cyan]{len(self.raw_data)}[/cyan] samples with [cyan]{len(self.raw_data.columns)}[/cyan] features\n")

        return self.raw_data

    def investigate_data(self) -> None:
        """Investigate and analyze data properties."""
        console.print(Panel.fit(
            "[bold magenta]STEP 2: DATA INVESTIGATION[/bold magenta]",
            border_style="magenta"
        ))

        investigator = DataInvestigator(self.raw_data)

        # Generate comprehensive report
        investigation_dir = self.experiment_dir / "investigation"
        correlation_threshold = self.cfg.preprocessing.get("correlation_threshold", 0.8)
        investigator.generate_report(str(investigation_dir), correlation_threshold=correlation_threshold)

        # Log investigation artifacts
        mlflow.log_artifacts(str(investigation_dir), artifact_path="investigation")

        console.print(f"[green]✓[/green] Investigation report saved to [cyan]{investigation_dir}[/cyan]\n")

    def preprocess_data(self) -> pd.DataFrame:
        """Preprocess the data."""
        console.print(Panel.fit(
            "[bold yellow]STEP 3: DATA PREPROCESSING[/bold yellow]",
            border_style="yellow"
        ))

        preprocessor = DataPreprocessor(self.raw_data)

        # Run preprocessing pipeline
        self.processed_data = preprocessor.preprocess_pipeline(
            handle_missing=self.cfg.preprocessing.handle_missing,
            remove_outliers=self.cfg.preprocessing.remove_outliers,
            encode_categorical=self.cfg.preprocessing.encode_categorical,
            scale_features=self.cfg.preprocessing.scale_features,
            remove_low_variance=self.cfg.preprocessing.remove_low_variance,
            remove_correlated=self.cfg.preprocessing.get("remove_correlated", False),
            numerical_strategy=self.cfg.preprocessing.numerical_strategy,
            categorical_strategy=self.cfg.preprocessing.categorical_strategy,
            outlier_method=self.cfg.preprocessing.outlier_method,
            outlier_threshold=self.cfg.preprocessing.outlier_threshold,
            encoding_type=self.cfg.preprocessing.encoding_type,
            scaling_method=self.cfg.preprocessing.scaling_method,
            variance_threshold=self.cfg.preprocessing.variance_threshold,
            correlation_threshold=self.cfg.preprocessing.get("correlation_threshold", 0.9),
            correlation_method=self.cfg.preprocessing.get("correlation_method", "pearson"),
        )

        # Save preprocessed data
        preprocessed_path = self.experiment_dir / "preprocessed_data.csv"
        self.processed_data.to_csv(preprocessed_path, index=False)
        mlflow.log_artifact(str(preprocessed_path))

        console.print(f"[green]✓[/green] Preprocessed data shape: [cyan]{self.processed_data.shape}[/cyan]\n")

        return self.processed_data

    def engineer_features(self) -> pd.DataFrame:
        """Engineer features."""
        console.print(Panel.fit(
            "[bold blue]STEP 4: FEATURE ENGINEERING[/bold blue]",
            border_style="blue"
        ))

        # For now, use processed data as-is
        # Can be extended with PCA, feature selection, etc.
        self.feature_data = self.processed_data.copy()

        console.print(f"[green]✓[/green] Using [cyan]{self.feature_data.shape[1]}[/cyan] features\n")

        return self.feature_data

    def cluster_data(self) -> np.ndarray:
        """Perform clustering."""
        console.print(Panel.fit(
            f"[bold green]STEP 5: CLUSTERING ({self.cfg.clustering.algorithm.upper()})[/bold green]",
            border_style="green"
        ))

        X = self.feature_data.values

        # Auto-tune hyperparameters if enabled
        if self.cfg.clustering.get("auto_tune", False):
            console.print("[bold yellow]🔧 Auto-tuning hyperparameters (this may take a few moments)...[/bold yellow]")
            logger.info("Auto-tuning hyperparameters...")

            from src.models.evaluation import (
                find_optimal_kmeans_params,
                find_optimal_hierarchical_params,
                find_optimal_gmm_params,
                find_optimal_spectral_params,
                find_optimal_minibatch_kmeans_params,
                find_optimal_hdbscan_params,
                find_optimal_birch_params,
                find_optimal_optics_params,
                find_optimal_meanshift_params,
                find_optimal_affinity_propagation_params,
                find_optimal_autoencoder_kmeans_params,
                find_optimal_dec_params,
            )

            algorithm = self.cfg.clustering.algorithm
            metric = self.cfg.clustering.get("tuning_metric", "silhouette")

            # Route to algorithm-specific tuner
            if algorithm == "kmeans":
                optimal_params = find_optimal_kmeans_params(
                    X,
                    k_range_min=self.cfg.clustering.get("k_range_min", 2),
                    k_range_max=self.cfg.clustering.get("k_range_max", 10),
                    init_options=self.cfg.clustering.get("init_options", None),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            elif algorithm == "dbscan":
                optimal_params = find_optimal_dbscan_params(
                    X, method=metric
                )

            elif algorithm == "hierarchical":
                optimal_params = find_optimal_hierarchical_params(
                    X,
                    k_range_min=self.cfg.clustering.get("k_range_min", 2),
                    k_range_max=self.cfg.clustering.get("k_range_max", 10),
                    linkage_options=self.cfg.clustering.get("linkage_options", None),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            elif algorithm == "gaussian_mixture":
                optimal_params = find_optimal_gmm_params(
                    X,
                    k_range_min=self.cfg.clustering.get("k_range_min", 2),
                    k_range_max=self.cfg.clustering.get("k_range_max", 10),
                    covariance_options=self.cfg.clustering.get("covariance_options", None),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            elif algorithm == "spectral":
                optimal_params = find_optimal_spectral_params(
                    X,
                    k_range_min=self.cfg.clustering.get("k_range_min", 2),
                    k_range_max=self.cfg.clustering.get("k_range_max", 10),
                    affinity_options=self.cfg.clustering.get("affinity_options", None),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            elif algorithm == "minibatch_kmeans":
                optimal_params = find_optimal_minibatch_kmeans_params(
                    X,
                    k_range_min=self.cfg.clustering.get("k_range_min", 2),
                    k_range_max=self.cfg.clustering.get("k_range_max", 10),
                    batch_size_options=self.cfg.clustering.get("batch_size_options", None),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            elif algorithm == "hdbscan":
                optimal_params = find_optimal_hdbscan_params(
                    X,
                    min_cluster_size_options=self.cfg.clustering.get("min_cluster_size_options", None),
                    min_samples_options=self.cfg.clustering.get("min_samples_options", None),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            elif algorithm == "birch":
                optimal_params = find_optimal_birch_params(
                    X,
                    k_range_min=self.cfg.clustering.get("k_range_min", 2),
                    k_range_max=self.cfg.clustering.get("k_range_max", 10),
                    threshold_range=self.cfg.clustering.get("threshold_range", None),
                    n_random_samples=self.cfg.clustering.get("n_random_samples", 40),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            elif algorithm == "optics":
                optimal_params = find_optimal_optics_params(
                    X,
                    min_samples_options=self.cfg.clustering.get("min_samples_options", None),
                    max_eps_range=self.cfg.clustering.get("max_eps_range", None),
                    cluster_method_options=self.cfg.clustering.get("cluster_method_options", None),
                    n_random_samples=self.cfg.clustering.get("n_random_samples", 40),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            elif algorithm == "meanshift":
                optimal_params = find_optimal_meanshift_params(
                    X,
                    bandwidth_range=self.cfg.clustering.get("bandwidth_range", None),
                    n_random_samples=self.cfg.clustering.get("n_random_samples", 20),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            elif algorithm == "affinity_propagation":
                optimal_params = find_optimal_affinity_propagation_params(
                    X,
                    damping_range=self.cfg.clustering.get("damping_range", (0.5, 0.95)),
                    preference_percentiles=self.cfg.clustering.get("preference_percentiles", None),
                    n_random_samples=self.cfg.clustering.get("n_random_samples", 30),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            elif algorithm == "autoencoder_kmeans":
                optimal_params = find_optimal_autoencoder_kmeans_params(
                    X,
                    k_range_min=self.cfg.clustering.get("k_range_min", 2),
                    k_range_max=self.cfg.clustering.get("k_range_max", 10),
                    encoding_dim_options=self.cfg.clustering.get("encoding_dim_options", None),
                    learning_rate_range=self.cfg.clustering.get("learning_rate_range", (0.0001, 0.01)),
                    n_trials=self.cfg.clustering.get("n_trials", 25),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            elif algorithm == "dec":
                optimal_params = find_optimal_dec_params(
                    X,
                    k_range_min=self.cfg.clustering.get("k_range_min", 2),
                    k_range_max=self.cfg.clustering.get("k_range_max", 10),
                    encoding_dim_options=self.cfg.clustering.get("encoding_dim_options", None),
                    learning_rate_range=self.cfg.clustering.get("learning_rate_range", (0.0001, 0.01)),
                    update_interval_range=self.cfg.clustering.get("update_interval_range", (100, 200)),
                    n_trials=self.cfg.clustering.get("n_trials", 20),
                    metric=metric,
                    random_state=self.cfg.seed
                )

            else:
                logger.warning(f"Auto-tuning not implemented for {algorithm}, skipping...")
                optimal_params = {}

            # Update config with optimal parameters and log to MLflow
            if optimal_params:
                # Display optimal parameters to user
                param_str = ", ".join([f"{k}={v}" for k, v in optimal_params.items() if k not in ['best_score', 'n_clusters']])
                console.print(f"[green]✓[/green] Optimal parameters found: [cyan]{param_str}[/cyan]")

                for param_name, param_value in optimal_params.items():
                    if param_name not in ['best_score', 'n_clusters']:  # Skip metadata
                        # Convert numpy types to Python types for Omegaconf
                        if hasattr(param_value, 'item'):
                            param_value = param_value.item()

                        # Update config
                        if param_name in self.cfg.clustering:
                            self.cfg.clustering[param_name] = type(self.cfg.clustering[param_name])(param_value)
                        else:
                            self.cfg.clustering[param_name] = param_value

                        # Log to MLflow
                        mlflow.log_param(f"optimal_{param_name}", param_value)

                logger.info(f"Optimal parameters: {optimal_params}")

            console.print("")  # Add blank line for spacing

        # Create and fit clustering model
        clustering_params = {
            k: v
            for k, v in self.cfg.clustering.items()
            if k not in ["algorithm", "auto_tune", "k_range_min", "k_range_max", "tuning_metric"]
        }

        self.model = create_clustering_model(
            self.cfg.clustering.algorithm, **clustering_params
        )

        self.labels = self.model.fit(X)

        # Save labels
        labels_df = pd.DataFrame({"cluster": self.labels})
        labels_path = self.experiment_dir / "cluster_labels.csv"
        labels_df.to_csv(labels_path, index=False)
        mlflow.log_artifact(str(labels_path))

        n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        console.print(f"[green]✓[/green] Found [cyan]{n_clusters}[/cyan] clusters\n")

        return self.labels

    def evaluate_clustering(self) -> dict:
        """Evaluate clustering results."""
        console.print(Panel.fit(
            "[bold cyan]STEP 6: EVALUATION[/bold cyan]",
            border_style="cyan"
        ))

        X = self.feature_data.values

        evaluator = ClusteringEvaluator(X, self.labels)

        # Get cluster centers if available
        cluster_centers = self.model.get_cluster_centers()

        # Evaluate all metrics
        metrics = evaluator.evaluate_all(cluster_centers)

        # Log metrics to MLflow
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, (int, float)):
                mlflow.log_metric(metric_name, metric_value)
                logger.info(f"{metric_name}: {metric_value}")

        # Save metrics to file
        metrics_df = pd.DataFrame([metrics])
        metrics_path = self.experiment_dir / "metrics.csv"
        metrics_df.to_csv(metrics_path, index=False)
        mlflow.log_artifact(str(metrics_path))

        return metrics

    def visualize_results(self) -> None:
        """Visualize clustering results."""
        console.print(Panel.fit(
            "[bold magenta]STEP 7: VISUALIZATION[/bold magenta]",
            border_style="magenta"
        ))

        X = self.feature_data.values
        feature_names = list(self.feature_data.columns)

        visualizer = ClusterVisualizer(X, self.labels, feature_names, random_state=self.cfg.seed)

        # Generate visualization directory
        viz_dir = self.experiment_dir / "visualizations"
        viz_dir.mkdir(parents=True, exist_ok=True)

        # Get silhouette samples if possible
        evaluator = ClusteringEvaluator(X, self.labels)
        try:
            silhouette_samples = evaluator.silhouette_samples_scores()
        except Exception as e:
            logger.warning(f"Could not compute silhouette samples: {e}")
            silhouette_samples = None

        # Generate all plots
        visualizer.generate_all_plots(str(viz_dir), silhouette_samples)

        # Log visualization artifacts
        mlflow.log_artifacts(str(viz_dir), artifact_path="visualizations")

    def run(self) -> None:
        """Run the complete clustering workflow."""
        try:
            # Setup experiment
            self.setup_experiment()

            # Execute workflow steps
            if self.cfg.workflow.load_data:
                self.load_data()

            if self.cfg.workflow.investigate:
                self.investigate_data()

            if self.cfg.workflow.preprocess:
                self.preprocess_data()
            else:
                self.processed_data = self.raw_data.copy()

            if self.cfg.workflow.feature_engineering:
                self.engineer_features()
            else:
                self.feature_data = self.processed_data.copy()

            if self.cfg.workflow.clustering:
                self.cluster_data()

            if self.cfg.workflow.evaluation:
                self.evaluate_clustering()

            if self.cfg.workflow.visualization:
                self.visualize_results()

            # Display success summary
            console.print("\n")
            console.print(Panel.fit(
                f"[bold green]✓ WORKFLOW COMPLETED SUCCESSFULLY[/bold green]\n\n"
                f"[cyan]Results Directory:[/cyan] {self.experiment_dir}\n"
                f"[cyan]MLflow Run ID:[/cyan] {self.run_id}\n"
                f"[cyan]Algorithm:[/cyan] {self.cfg.clustering.algorithm}\n"
                f"[cyan]Clusters Found:[/cyan] {len(set(self.labels)) - (1 if -1 in self.labels else 0)}",
                title="[bold]Workflow Summary[/bold]",
                border_style="green"
            ))

            mlflow.log_param("status", "success")

        except Exception as e:
            logger.error(f"Workflow failed with error: {e}", exc_info=True)
            mlflow.log_param("status", "failed")
            raise

        finally:
            # End MLflow run
            mlflow.end_run()


@click.command()
@click.option(
    "--config-path",
    type=str,
    default="configs",
    help="Path to configuration directory",
)
@click.option(
    "--config-name",
    type=str,
    default="config",
    help="Name of the configuration file",
)
@click.option(
    "--data-path",
    type=str,
    default=None,
    help="Override data path",
)
@click.option(
    "--algorithm",
    type=click.Choice(
        [
            "kmeans",
            "dbscan",
            "hierarchical",
            "gaussian_mixture",
            "hdbscan",
            "meanshift",
            "spectral",
            "optics",
            "affinity_propagation",
            "birch",
            "minibatch_kmeans",
            "autoencoder_kmeans",
            "dec",
        ]
    ),
    default=None,
    help="Clustering algorithm to use",
)
@click.option(
    "--n-clusters",
    type=int,
    default=None,
    help="Number of clusters (for applicable algorithms)",
)
@click.option(
    "--auto-tune",
    is_flag=True,
    help="Automatically tune hyperparameters",
)
def main(
    config_path: str,
    config_name: str,
    data_path: Optional[str],
    algorithm: Optional[str],
    n_clusters: Optional[int],
    auto_tune: bool,
) -> None:
    """
    Clustering workflow CLI.

    Examples:
        python main.py
        python main.py --algorithm=kmeans --n-clusters=4
        python main.py --data-path=data/custom.csv --algorithm=dbscan
        python main.py --algorithm=kmeans --auto-tune
    """
    # Initialize Hydra
    with hydra.initialize(version_base=None, config_path=config_path):
        # Build overrides list
        overrides = []
        if algorithm:
            overrides.append(f"clustering={algorithm}")

        # Compose config with all overrides
        cfg = hydra.compose(config_name=config_name, overrides=overrides)

        # Override with CLI arguments
        if data_path:
            cfg.data.data_path = data_path

        if n_clusters:
            if "n_clusters" in cfg.clustering:
                cfg.clustering.n_clusters = n_clusters
            elif "n_components" in cfg.clustering:
                cfg.clustering.n_components = n_clusters

        if auto_tune:
            cfg.clustering.auto_tune = True

        # Setup logger
        logger_instance = setup_logger("clustering_workflow", log_dir=cfg.paths.logs_dir)

        # Display welcome banner
        console.print("\n")
        console.print(Panel.fit(
            "[bold cyan]CLUSTERING WORKFLOW FRAMEWORK[/bold cyan]\n"
            f"[yellow]Algorithm:[/yellow] {cfg.clustering.algorithm}\n"
            f"[yellow]Data Path:[/yellow] {cfg.data.data_path}",
            title="[bold]Welcome[/bold]",
            border_style="blue"
        ))

        logger_instance.info("Starting clustering workflow")

        # Run workflow
        workflow = ClusteringWorkflow(cfg)
        workflow.run()


if __name__ == "__main__":
    main()
