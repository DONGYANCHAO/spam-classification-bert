"""Model management utilities for MLflow."""

import os
import sys
import argparse
import json
from datetime import datetime

import mlflow
from mlflow.tracking import MlflowClient


def get_client(tracking_uri: str = None) -> MlflowClient:
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient()


def list_models(client: MlflowClient) -> None:
    print("\nRegistered Models:")
    print("-" * 50)
    for rm in client.search_registered_models():
        print(f"\nModel: {rm.name}")
        print(f"  Description: {rm.description or 'N/A'}")
        versions = client.search_model_versions(f"name='{rm.name}'")
        for mv in versions:
            print(f"  Version {mv.version}: stage={mv.current_stage}, status={mv.status}")


def list_experiments(client: MlflowClient) -> None:
    print("\nExperiments:")
    print("-" * 50)
    for exp in client.search_experiments():
        print(f"  ID: {exp.experiment_id}, Name: {exp.name}")


def promote_model(
    client: MlflowClient,
    model_name: str,
    version: str,
    stage: str = "Production",
    archive_existing: bool = True,
) -> None:
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=archive_existing,
    )
    print(f"Model {model_name} version {version} promoted to {stage}")


def compare_runs(client: MlflowClient, experiment_name: str, metric: str = "val_f1") -> None:
    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        print(f"Experiment '{experiment_name}' not found")
        return

    runs = client.search_runs(experiment_ids=[experiment.experiment_id])

    print(f"\nRuns in experiment '{experiment_name}' (sorted by {metric}):")
    print("-" * 80)

    sorted_runs = sorted(
        runs, key=lambda r: r.data.metrics.get(metric, 0), reverse=True
    )

    for run in sorted_runs[:10]:
        metrics = run.data.metrics
        params = run.data.params
        print(f"\nRun ID: {run.info.run_id[:8]}...")
        print(f"  {metric}: {metrics.get(metric, 'N/A'):.4f}")
        print(f"  val_accuracy: {metrics.get('val_accuracy', 'N/A'):.4f}")
        print(f"  lr: {params.get('learning_rate', 'N/A')}")
        print(f"  batch_size: {params.get('batch_size', 'N/A')}")


def get_best_run(client: MlflowClient, experiment_name: str, metric: str = "val_f1"):
    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        return None

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )

    return runs[0] if runs else None


def register_best_model(
    client: MlflowClient,
    experiment_name: str,
    model_name: str,
    metric: str = "val_f1",
) -> None:
    best_run = get_best_run(client, experiment_name, metric)

    if not best_run:
        print(f"No runs found in experiment '{experiment_name}'")
        return

    model_uri = f"runs:/{best_run.info.run_id}/model"
    model_version = mlflow.register_model(model_uri, model_name)

    print(f"Registered model '{model_name}' version {model_version.version}")
    print(f"Run ID: {best_run.info.run_id}")
    print(f"Best {metric}: {best_run.data.metrics.get(metric, 'N/A'):.4f}")


def export_model(
    client: MlflowClient,
    model_name: str,
    version: str,
    output_path: str,
) -> None:
    model_version = client.get_model_version(model_name, version)
    run_id = model_version.run_id
    model_uri = f"runs:/{run_id}/model"

    mlflow.artifacts.download_artifacts(model_uri, dst_path=output_path)
    print(f"Model exported to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Model management utilities")
    parser.add_argument("--tracking-uri", type=str, default="http://localhost:5000")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("list-models", help="List registered models")
    subparsers.add_parser("list-experiments", help="List experiments")

    promote_parser = subparsers.add_parser("promote", help="Promote model version")
    promote_parser.add_argument("--model-name", required=True)
    promote_parser.add_argument("--version", required=True)
    promote_parser.add_argument("--stage", default="Production")

    compare_parser = subparsers.add_parser("compare", help="Compare runs")
    compare_parser.add_argument("--experiment", default="spam_classification")
    compare_parser.add_argument("--metric", default="val_f1")

    register_parser = subparsers.add_parser("register-best", help="Register best model")
    register_parser.add_argument("--experiment", default="spam_classification")
    register_parser.add_argument("--model-name", default="spam_bert_classifier")
    register_parser.add_argument("--metric", default="val_f1")

    export_parser = subparsers.add_parser("export", help="Export model")
    export_parser.add_argument("--model-name", required=True)
    export_parser.add_argument("--version", required=True)
    export_parser.add_argument("--output", default="exported_model")

    args = parser.parse_args()

    client = get_client(args.tracking_uri)

    if args.command == "list-models":
        list_models(client)
    elif args.command == "list-experiments":
        list_experiments(client)
    elif args.command == "promote":
        promote_model(client, args.model_name, args.version, args.stage)
    elif args.command == "compare":
        compare_runs(client, args.experiment, args.metric)
    elif args.command == "register-best":
        register_best_model(client, args.experiment, args.model_name, args.metric)
    elif args.command == "export":
        export_model(client, args.model_name, args.version, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
