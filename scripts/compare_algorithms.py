#!/usr/bin/env python
"""
Compare clustering algorithm performance across multiple runs.

This script analyzes results from all clustering algorithms and generates
comparison reports and visualizations.
"""

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rich.console import Console
from rich.table import Table

logger = logging.getLogger(__name__)
console = Console()


def find_result_directories(
    results_dir: Path,
    pattern: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[Path]:
    """
    Find result directories matching a pattern.

    Args:
        results_dir: Base results directory
        pattern: Glob pattern to match (e.g., "*_20260108_*")
        limit: Maximum number of results to return (most recent)

    Returns:
        List of result directory paths
    """
    if pattern:
        dirs = sorted(results_dir.glob(pattern), key=lambda x: x.name)
    else:
        dirs = sorted(results_dir.glob("*_*_*"), key=lambda x: x.name)

    if limit:
        # Get the most recent runs
        dirs = dirs[-limit:]

    return dirs


def load_results(result_dirs: List[Path]) -> pd.DataFrame:
    """
    Load metrics from result directories.

    Args:
        result_dirs: List of result directory paths

    Returns:
        DataFrame with all metrics
    """
    data = []

    for run_dir in result_dirs:
        metrics_file = run_dir / "metrics.csv"
        if not metrics_file.exists():
            logger.warning(f"No metrics file found in {run_dir}")
            continue

        # Load metrics
        metrics = pd.read_csv(metrics_file)

        # Extract algorithm name from directory
        algo_name = run_dir.name.rsplit("_", 2)[0]

        # Parse timestamp
        parts = run_dir.name.rsplit("_", 2)
        if len(parts) == 3:
            timestamp = f"{parts[1]}_{parts[2]}"
        else:
            timestamp = "unknown"

        row = {
            "algorithm": algo_name,
            "timestamp": timestamp,
            "run_dir": str(run_dir),
        }

        # Add all metrics
        for col in metrics.columns:
            row[col] = metrics[col].values[0]

        data.append(row)

    return pd.DataFrame(data)


def create_comparison_table(df: pd.DataFrame) -> Table:
    """
    Create a rich table for comparison.

    Args:
        df: DataFrame with metrics

    Returns:
        Rich Table object
    """
    table = Table(title="Clustering Algorithm Comparison", show_header=True)

    table.add_column("Algorithm", style="cyan", width=20)
    table.add_column("Clusters", justify="right", style="green")
    table.add_column("Silhouette", justify="right", style="yellow")
    table.add_column("Davies-Bouldin", justify="right", style="magenta")
    table.add_column("Calinski-Harabasz", justify="right", style="blue")
    table.add_column("Noise", justify="right", style="red")

    # Sort by silhouette score (descending)
    df_sorted = df.sort_values("silhouette_score", ascending=False)

    for _, row in df_sorted.iterrows():
        noise = int(row.get("noise_points", 0))
        table.add_row(
            row["algorithm"],
            str(int(row["n_clusters"])),
            f"{row['silhouette_score']:.4f}",
            f"{row['davies_bouldin_index']:.4f}",
            f"{row['calinski_harabasz_score']:.2f}",
            str(noise) if noise > 0 else "-",
        )

    return table


def create_comparison_plots(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Create comparison visualizations.

    Args:
        df: DataFrame with metrics
        output_dir: Directory to save plots
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set style
    sns.set_style("whitegrid")
    plt.rcParams["figure.figsize"] = (14, 10)

    # 1. Metric comparison bar plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Silhouette Score (higher is better)
    df_sorted = df.sort_values("silhouette_score", ascending=True)
    axes[0, 0].barh(df_sorted["algorithm"], df_sorted["silhouette_score"], color="skyblue")
    axes[0, 0].set_xlabel("Silhouette Score", fontsize=12)
    axes[0, 0].set_title("Silhouette Score (Higher is Better)", fontsize=14, fontweight="bold")
    axes[0, 0].axvline(x=0.5, color="red", linestyle="--", alpha=0.7, label="Good threshold")
    axes[0, 0].legend()

    # Davies-Bouldin Index (lower is better)
    df_sorted = df[df["davies_bouldin_index"] != np.inf].sort_values(
        "davies_bouldin_index", ascending=False
    )
    axes[0, 1].barh(df_sorted["algorithm"], df_sorted["davies_bouldin_index"], color="coral")
    axes[0, 1].set_xlabel("Davies-Bouldin Index", fontsize=12)
    axes[0, 1].set_title("Davies-Bouldin Index (Lower is Better)", fontsize=14, fontweight="bold")
    axes[0, 1].axvline(x=1.0, color="red", linestyle="--", alpha=0.7, label="Good threshold")
    axes[0, 1].legend()

    # Calinski-Harabasz Score (higher is better)
    df_sorted = df.sort_values("calinski_harabasz_score", ascending=True)
    axes[1, 0].barh(
        df_sorted["algorithm"], df_sorted["calinski_harabasz_score"], color="lightgreen"
    )
    axes[1, 0].set_xlabel("Calinski-Harabasz Score", fontsize=12)
    axes[1, 0].set_title(
        "Calinski-Harabasz Score (Higher is Better)", fontsize=14, fontweight="bold"
    )

    # Number of clusters
    df_sorted = df.sort_values("n_clusters", ascending=True)
    axes[1, 1].barh(df_sorted["algorithm"], df_sorted["n_clusters"], color="plum")
    axes[1, 1].set_xlabel("Number of Clusters", fontsize=12)
    axes[1, 1].set_title("Number of Clusters Found", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_dir / "metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Scatter plot: Silhouette vs Davies-Bouldin
    fig, ax = plt.subplots(figsize=(12, 8))

    df_clean = df[df["davies_bouldin_index"] != np.inf]

    scatter = ax.scatter(
        df_clean["silhouette_score"],
        df_clean["davies_bouldin_index"],
        s=df_clean["n_clusters"] * 100,
        alpha=0.6,
        c=range(len(df_clean)),
        cmap="viridis",
    )

    # Annotate points
    for _, row in df_clean.iterrows():
        ax.annotate(
            row["algorithm"],
            (row["silhouette_score"], row["davies_bouldin_index"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )

    ax.set_xlabel("Silhouette Score (Higher is Better)", fontsize=12)
    ax.set_ylabel("Davies-Bouldin Index (Lower is Better)", fontsize=12)
    ax.set_title(
        "Algorithm Quality Comparison\n(Top-right is best: High Silhouette, Low Davies-Bouldin)",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)

    # Add ideal region
    ax.axvline(x=0.5, color="green", linestyle="--", alpha=0.3, label="Good Silhouette")
    ax.axhline(y=0.6, color="green", linestyle="--", alpha=0.3, label="Good Davies-Bouldin")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "quality_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Heatmap of normalized metrics
    metrics_for_heatmap = [
        "silhouette_score",
        "davies_bouldin_index",
        "calinski_harabasz_score",
    ]

    df_heatmap = df[["algorithm"] + metrics_for_heatmap].copy()

    # Normalize metrics (0-1 scale where 1 is best)
    df_heatmap["silhouette_norm"] = (
        df_heatmap["silhouette_score"] - df_heatmap["silhouette_score"].min()
    ) / (df_heatmap["silhouette_score"].max() - df_heatmap["silhouette_score"].min())

    # Davies-Bouldin: invert (lower is better)
    df_clean_db = df_heatmap[df_heatmap["davies_bouldin_index"] != np.inf]
    if len(df_clean_db) > 0:
        db_min = df_clean_db["davies_bouldin_index"].min()
        db_max = df_clean_db["davies_bouldin_index"].max()
        df_heatmap["davies_bouldin_norm"] = 1 - (
            (df_heatmap["davies_bouldin_index"] - db_min) / (db_max - db_min)
        )
        df_heatmap.loc[df_heatmap["davies_bouldin_index"] == np.inf, "davies_bouldin_norm"] = 0

    df_heatmap["calinski_norm"] = (
        df_heatmap["calinski_harabasz_score"] - df_heatmap["calinski_harabasz_score"].min()
    ) / (
        df_heatmap["calinski_harabasz_score"].max()
        - df_heatmap["calinski_harabasz_score"].min()
    )

    # Create heatmap data
    heatmap_data = df_heatmap[["silhouette_norm", "davies_bouldin_norm", "calinski_norm"]].values
    algorithms = df_heatmap["algorithm"].values

    fig, ax = plt.subplots(figsize=(10, len(algorithms) * 0.5 + 2))
    im = ax.imshow(heatmap_data, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    # Set ticks
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Silhouette", "Davies-Bouldin\n(inverted)", "Calinski-Harabasz"])
    ax.set_yticks(range(len(algorithms)))
    ax.set_yticklabels(algorithms)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Normalized Score (1 = Best)", rotation=270, labelpad=20)

    # Add values
    for i in range(len(algorithms)):
        for j in range(3):
            text = ax.text(
                j, i, f"{heatmap_data[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9
            )

    ax.set_title("Normalized Metrics Heatmap (Higher is Better)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    console.print(f"[green]✓[/green] Comparison plots saved to {output_dir}")


def generate_report(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Generate a comprehensive comparison report.

    Args:
        df: DataFrame with metrics
        output_dir: Directory to save report
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "comparison_report.md"

    with open(report_path, "w") as f:
        f.write("# Clustering Algorithm Comparison Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Algorithms Compared:** {len(df)}\n\n")

        # Summary statistics
        f.write("## Summary Statistics\n\n")
        f.write("| Metric | Mean | Std | Min | Max |\n")
        f.write("|--------|------|-----|-----|-----|\n")

        for metric in ["silhouette_score", "davies_bouldin_index", "calinski_harabasz_score"]:
            df_clean = df[df[metric] != np.inf]
            f.write(
                f"| {metric} | {df_clean[metric].mean():.4f} | "
                f"{df_clean[metric].std():.4f} | {df_clean[metric].min():.4f} | "
                f"{df_clean[metric].max():.4f} |\n"
            )

        f.write("\n")

        # Detailed results
        f.write("## Detailed Results\n\n")
        f.write("| Algorithm | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | Noise Points |\n")
        f.write("|-----------|----------|------------|----------------|-------------------|-------------|\n")

        df_sorted = df.sort_values("silhouette_score", ascending=False)
        for _, row in df_sorted.iterrows():
            noise = int(row.get("noise_points", 0))
            f.write(
                f"| {row['algorithm']} | {int(row['n_clusters'])} | "
                f"{row['silhouette_score']:.4f} | {row['davies_bouldin_index']:.4f} | "
                f"{row['calinski_harabasz_score']:.2f} | {noise} |\n"
            )

        f.write("\n")

        # Best performers
        f.write("## Best Performers\n\n")

        best_silhouette = df.loc[df["silhouette_score"].idxmax()]
        f.write(f"**Best Silhouette Score:** {best_silhouette['algorithm']} ")
        f.write(f"({best_silhouette['silhouette_score']:.4f})\n\n")

        df_db = df[df["davies_bouldin_index"] != np.inf]
        if len(df_db) > 0:
            best_db = df_db.loc[df_db["davies_bouldin_index"].idxmin()]
            f.write(f"**Best Davies-Bouldin Index:** {best_db['algorithm']} ")
            f.write(f"({best_db['davies_bouldin_index']:.4f})\n\n")

        best_ch = df.loc[df["calinski_harabasz_score"].idxmax()]
        f.write(f"**Best Calinski-Harabasz Score:** {best_ch['algorithm']} ")
        f.write(f"({best_ch['calinski_harabasz_score']:.2f})\n\n")

        # Algorithm categories
        f.write("## Algorithm Categories\n\n")

        traditional = [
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
        ]
        deep_learning = ["autoencoder_kmeans", "dec"]

        f.write("### Traditional Algorithms\n")
        df_trad = df[df["algorithm"].isin(traditional)]
        f.write(f"- Count: {len(df_trad)}\n")
        f.write(f"- Avg Silhouette: {df_trad['silhouette_score'].mean():.4f}\n\n")

        f.write("### Deep Learning Algorithms\n")
        df_dl = df[df["algorithm"].isin(deep_learning)]
        f.write(f"- Count: {len(df_dl)}\n")
        if len(df_dl) > 0:
            f.write(f"- Avg Silhouette: {df_dl['silhouette_score'].mean():.4f}\n\n")

        # Recommendations
        f.write("## Recommendations\n\n")
        f.write("Based on the comparison results:\n\n")

        # Top 3 by silhouette
        top3 = df.nlargest(3, "silhouette_score")
        f.write("**Top 3 Algorithms by Silhouette Score:**\n")
        for i, (_, row) in enumerate(top3.iterrows(), 1):
            f.write(f"{i}. {row['algorithm']} ({row['silhouette_score']:.4f})\n")
        f.write("\n")

        # Noise-handling algorithms
        if "noise_points" in df.columns:
            df_noise = df[df["noise_points"] > 0]
            if len(df_noise) > 0:
                f.write("**Algorithms with Noise Detection:**\n")
                for _, row in df_noise.iterrows():
                    f.write(
                        f"- {row['algorithm']}: {int(row['noise_points'])} noise points "
                        f"({row['noise_points']/50*100:.1f}%)\n"
                    )
                f.write("\n")

        f.write("## Visualizations\n\n")
        f.write("- [Metrics Comparison](metrics_comparison.png)\n")
        f.write("- [Quality Scatter Plot](quality_scatter.png)\n")
        f.write("- [Metrics Heatmap](metrics_heatmap.png)\n")

    console.print(f"[green]✓[/green] Report saved to {report_path}")


def main() -> None:
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Compare clustering algorithm performance",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare last 13 runs
  python scripts/compare_algorithms.py

  # Compare runs from specific date
  python scripts/compare_algorithms.py --pattern "*_20260108_*"

  # Compare last 5 runs
  python scripts/compare_algorithms.py --limit 5

  # Specify custom output directory
  python scripts/compare_algorithms.py --output comparison_results
        """,
    )

    parser.add_argument(
        "--results-dir",
        type=str,
        default="data/results",
        help="Results directory (default: data/results)",
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default=None,
        help="Pattern to match result directories (e.g., '*_20260108_*')",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=13,
        help="Maximum number of recent runs to compare (default: 13)",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/comparison",
        help="Output directory for comparison results (default: data/comparison)",
    )

    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating plots",
    )

    args = parser.parse_args()

    # Setup
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output)

    if not results_dir.exists():
        console.print(f"[red]✗[/red] Results directory not found: {results_dir}")
        return

    # Find result directories
    result_dirs = find_result_directories(results_dir, args.pattern, args.limit)

    if not result_dirs:
        console.print("[red]✗[/red] No result directories found")
        return

    console.print(f"[cyan]Found {len(result_dirs)} result directories[/cyan]\n")

    # Load results
    df = load_results(result_dirs)

    if df.empty:
        console.print("[red]✗[/red] No valid results loaded")
        return

    # Display comparison table
    table = create_comparison_table(df)
    console.print(table)
    console.print()

    # Generate plots
    if not args.no_plots:
        console.print("[cyan]Generating comparison plots...[/cyan]")
        create_comparison_plots(df, output_dir)
        console.print()

    # Generate report
    console.print("[cyan]Generating comparison report...[/cyan]")
    generate_report(df, output_dir)
    console.print()

    # Save CSV
    csv_path = output_dir / "comparison_data.csv"
    df.to_csv(csv_path, index=False)
    console.print(f"[green]✓[/green] Comparison data saved to {csv_path}")

    console.print(f"\n[bold green]✓ Comparison complete![/bold green]")
    console.print(f"[cyan]Results saved to: {output_dir}[/cyan]")


if __name__ == "__main__":
    main()
