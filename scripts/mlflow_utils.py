"""
MLflow utilities for model lifecycle management.
"""
import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient


def set_tracking_uri(uri: str) -> None:
    """Set MLflow tracking URI."""
    mlflow.set_tracking_uri(uri)
    print(f"MLflow tracking URI set to: {uri}")


def get_client() -> MlflowClient:
    """Get MLflow client."""
    return MlflowClient()


def list_experiments() -> None:
    """List all experiments."""
    client = get_client()
    experiments = client.search_experiments()

    print("\nExperiments:")
    print("-" * 80)
    print(f"{'ID':<20} {'Name':<30} {'Status':<10}")
    print("-" * 80)
    for exp in experiments:
        status = "Active" if exp.lifecycle_stage == "active" else "Deleted"
        print(f"{exp.experiment_id:<20} {exp.name:<30} {status:<10}")


def list_runs(experiment_name: str) -> None:
    """List runs for an experiment."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        print(f"Experiment '{experiment_name}' not found")
        return

    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

    if runs.empty:
        print(f"No runs found for experiment '{experiment_name}'")
        return

    print(f"\nRuns for experiment '{experiment_name}':")
    print("-" * 100)
    print(f"{'Run ID':<25} {'Status':<10} {'Metrics':<50}")
    print("-" * 100)

    for _, run in runs.iterrows():
        run_id = run['run_id'][:22]
        status = run['status']
        metrics = []
        for col in runs.columns:
            if col.startswith('metrics.'):
                metric_name = col.replace('metrics.', '')
                metric_value = run[col]
                if not pd.isna(metric_value):
                    metrics.append(f"{metric_name}={metric_value:.4f}")
        metrics_str = ", ".join(metrics[:3])
        print(f"{run_id:<25} {status:<10} {metrics_str:<50}")


def list_registered_models() -> None:
    """List all registered models."""
    client = get_client()
    models = client.search_registered_models()

    print("\nRegistered Models:")
    print("-" * 80)
    print(f"{'Name':<30} {'Latest Version':<15} {'Status':<15}")
    print("-" * 80)
    for model in models:
        latest_version = model.latest_versions[0].version if model.latest_versions else "N/A"
        status = model.latest_versions[0].status if model.latest_versions else "N/A"
        print(f"{model.name:<30} {latest_version:<15} {status:<15}")


def promote_model(
    model_name: str,
    version: int,
    stage: str,
    description: Optional[str] = None,
) -> None:
    """
    Promote model to a specific stage.

    Args:
        model_name: Registered model name
        version: Model version
        stage: Target stage (Staging, Production, Archived)
        description: Optional description
    """
    client = get_client()

    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=(stage == "Production"),
    )

    if description:
        client.update_model_version(
            name=model_name,
            version=version,
            description=description,
        )

    print(f"Model '{model_name}' version {version} promoted to '{stage}'")


def compare_runs(run_ids: list) -> None:
    """
    Compare multiple runs.

    Args:
        run_ids: List of run IDs to compare
    """
    runs = []
    for run_id in run_ids:
        run = mlflow.get_run(run_id)
        runs.append(run)

    print("\nRun Comparison:")
    print("-" * 100)

    # Collect all metrics
    all_metrics = set()
    for run in runs:
        all_metrics.update(run.data.metrics.keys())

    # Print header
    header = f"{'Metric':<25}"
    for i, run in enumerate(runs):
        header += f"{'Run ' + str(i+1):<20}"
    print(header)
    print("-" * 100)

    # Print metrics
    for metric in sorted(all_metrics):
        row = f"{metric:<25}"
        for run in runs:
            value = run.data.metrics.get(metric, "N/A")
            if value != "N/A":
                value = f"{value:.4f}"
            row += f"{value:<20}"
        print(row)

    # Print params
    print("\n" + "-" * 100)
    all_params = set()
    for run in runs:
        all_params.update(run.data.params.keys())

    header = f"{'Parameter':<25}"
    for i, run in enumerate(runs):
        header += f"{'Run ' + str(i+1):<20}"
    print(header)
    print("-" * 100)

    for param in sorted(all_params):
        row = f"{param:<25}"
        for run in runs:
            value = run.data.params.get(param, "N/A")
            row += f"{str(value):<20}"
        print(row)


def download_model(
    model_name: str,
    version: Optional[int] = None,
    stage: Optional[str] = None,
    output_path: str = "./downloaded_model",
) -> None:
    """
    Download model artifact.

    Args:
        model_name: Registered model name
        version: Model version (optional)
        stage: Model stage (optional)
        output_path: Output directory path
    """
    if version:
        model_uri = f"models:/{model_name}/{version}"
    elif stage:
        model_uri = f"models:/{model_name}/{stage}"
    else:
        model_uri = f"models:/{model_name}/latest"

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri,
        dst_path=str(output_path),
    )

    print(f"Model downloaded to: {output_path}")


def delete_run(run_id: str) -> None:
    """Delete a run."""
    client = get_client()
    client.delete_run(run_id)
    print(f"Run {run_id} deleted")


def restore_run(run_id: str) -> None:
    """Restore a deleted run."""
    client = get_client()
    client.restore_run(run_id)
    print(f"Run {run_id} restored")


def main() -> None:
    """Main function for CLI."""
    parser = argparse.ArgumentParser(description="MLflow Model Management CLI")
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
        help="MLflow tracking URI",
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # List experiments
    subparsers.add_parser("list-experiments", help="List all experiments")

    # List runs
    list_runs_parser = subparsers.add_parser("list-runs", help="List runs for an experiment")
    list_runs_parser.add_argument("--experiment", type=str, required=True, help="Experiment name")

    # List models
    subparsers.add_parser("list-models", help="List registered models")

    # Promote model
    promote_parser = subparsers.add_parser("promote", help="Promote model version")
    promote_parser.add_argument("--model", type=str, required=True, help="Model name")
    promote_parser.add_argument("--version", type=int, required=True, help="Model version")
    promote_parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["Staging", "Production", "Archived"],
        help="Target stage",
    )
    promote_parser.add_argument("--description", type=str, help="Optional description")

    # Compare runs
    compare_parser = subparsers.add_parser("compare", help="Compare runs")
    compare_parser.add_argument("--run-ids", type=str, nargs="+", required=True, help="Run IDs")

    # Download model
    download_parser = subparsers.add_parser("download", help="Download model")
    download_parser.add_argument("--model", type=str, required=True, help="Model name")
    download_parser.add_argument("--version", type=int, help="Model version")
    download_parser.add_argument("--stage", type=str, help="Model stage")
    download_parser.add_argument("--output", type=str, default="./downloaded_model", help="Output path")

    # Delete run
    delete_parser = subparsers.add_parser("delete-run", help="Delete a run")
    delete_parser.add_argument("--run-id", type=str, required=True, help="Run ID")

    # Restore run
    restore_parser = subparsers.add_parser("restore-run", help="Restore a deleted run")
    restore_parser.add_argument("--run-id", type=str, required=True, help="Run ID")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    set_tracking_uri(args.tracking_uri)

    if args.command == "list-experiments":
        list_experiments()
    elif args.command == "list-runs":
        list_runs(args.experiment)
    elif args.command == "list-models":
        list_registered_models()
    elif args.command == "promote":
        promote_model(args.model, args.version, args.stage, args.description)
    elif args.command == "compare":
        compare_runs(args.run_ids)
    elif args.command == "download":
        download_model(args.model, args.version, args.stage, args.output)
    elif args.command == "delete-run":
        delete_run(args.run_id)
    elif args.command == "restore-run":
        restore_run(args.run_id)


if __name__ == "__main__":
    main()
