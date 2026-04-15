from typing import Optional

import mlflow
from mlflow.tracking import MlflowClient

from src.config import Config


class ModelRegistryManager:
    def __init__(self, config: Config):
        self.config = config
        self.client = MlflowClient(config.mlflow.tracking_uri)
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)

    def get_latest_version(self, stage: str = "None") -> tuple[str, int]:
        versions = self.client.get_latest_versions(
            self.config.mlflow.registered_model_name, stages=[stage]
        )
        if not versions:
            raise ValueError(f"No model found in stage: {stage}")
        version = versions[0]
        return version.version, version.run_id

    def transition_model_stage(
        self, version: int, stage: str, archive_existing: bool = True
    ) -> None:
        self.client.transition_model_version_stage(
            name=self.config.mlflow.registered_model_name,
            version=version,
            stage=stage,
            archive_existing_versions=archive_existing,
        )
        print(f"Model version {version} transitioned to {stage}")

    def promote_to_production(self, version: int) -> None:
        self.transition_model_stage(version, "Production")

    def promote_to_staging(self, version: int) -> None:
        self.transition_model_stage(version, "Staging")

    def archive_model(self, version: int) -> None:
        self.transition_model_stage(version, "Archived")

    def list_all_versions(self) -> list[dict]:
        versions = self.client.search_model_versions(
            f"name='{self.config.mlflow.registered_model_name}'"
        )
        return [
            {
                "version": v.version,
                "stage": v.current_stage,
                "run_id": v.run_id,
                "status": v.status,
            }
            for v in versions
        ]

    def compare_model_versions(self, version1: int, version2: int) -> dict:
        def get_version_metrics(version: int) -> dict:
            versions = self.client.search_model_versions(
                f"name='{self.config.mlflow.registered_model_name}' and version='{version}'"
            )
            if not versions:
                return {}
            run_id = versions[0].run_id
            run = mlflow.get_run(run_id)
            return run.data.metrics

        metrics_v1 = get_version_metrics(version1)
        metrics_v2 = get_version_metrics(version2)

        comparison = {}
        all_keys = set(metrics_v1.keys()) | set(metrics_v2.keys())
        for key in all_keys:
            comparison[key] = {
                f"v{version1}": metrics_v1.get(key),
                f"v{version2}": metrics_v2.get(key),
            }

        return comparison

    def get_model_uri(self, version: Optional[int] = None, stage: str = "Production") -> str:
        if version:
            return f"models:/{self.config.mlflow.registered_model_name}/{version}"
        return f"models:/{self.config.mlflow.registered_model_name}/{stage}"


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Model Registry Management")
    parser.add_argument("--list", action="store_true", help="List all model versions")
    parser.add_argument("--promote", type=int, help="Version to promote to Production")
    parser.add_argument("--stage", type=int, help="Version to promote to Staging")
    parser.add_argument("--archive", type=int, help="Version to archive")
    parser.add_argument("--compare", nargs=2, type=int, help="Compare two versions")

    args = parser.parse_args()
    config = Config()
    manager = ModelRegistryManager(config)

    if args.list:
        versions = manager.list_all_versions()
        print("\nModel Versions:")
        for v in versions:
            print(
                f"  Version {v['version']}: {v['stage']} (run: {v['run_id'][:8]}..., status: {v['status']})"
            )

    if args.promote:
        manager.promote_to_production(args.promote)

    if args.stage:
        manager.promote_to_staging(args.stage)

    if args.archive:
        manager.archive_model(args.archive)

    if args.compare:
        comparison = manager.compare_model_versions(args.compare[0], args.compare[1])
        print(f"\nComparison between v{args.compare[0]} and v{args.compare[1]}:")
        for metric, values in comparison.items():
            print(f"  {metric}: {values}")


if __name__ == "__main__":
    main()
