"""Configuration management for spam classification project."""

import os
from dataclasses import dataclass, field
from typing import List, Optional

import yaml


@dataclass
class TrainingConfig:
    lr: float = 2e-5
    batch_size: int = 16
    epochs: int = 5
    max_seq_len: int = 128
    random_seed: int = 42
    train_test_split: float = 0.2
    early_stopping_patience: int = 3
    model_name: str = "bert-base-uncased"
    num_labels: int = 2


@dataclass
class MLflowConfig:
    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "spam_classification"
    run_name: Optional[str] = None
    registered_model_name: str = "spam_bert_classifier"


@dataclass
class DataConfig:
    data_path: str = "data/email_spam.csv"
    text_column: str = "text"
    label_column: str = "label"
    title_column: str = "title"


@dataclass
class Config:
    training: TrainingConfig = field(default_factory=TrainingConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
    data: DataConfig = field(default_factory=DataConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        training = TrainingConfig(**data.get("training", {}))
        mlflow = MLflowConfig(**data.get("mlflow", {}))
        data_cfg = DataConfig(**data.get("data", {}))

        return cls(training=training, mlflow=mlflow, data=data_cfg)

    def to_yaml(self, path: str) -> None:
        data = {
            "training": self.training.__dict__,
            "mlflow": self.mlflow.__dict__,
            "data": self.data.__dict__,
        }
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False)


def load_config(config_path: Optional[str] = None) -> Config:
    if config_path and os.path.exists(config_path):
        return Config.from_yaml(config_path)
    return Config()
