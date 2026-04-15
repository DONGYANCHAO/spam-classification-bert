from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainingConfig:
    model_name: str = "bert-base-uncased"
    max_seq_len: int = 128
    batch_size: int = 16
    epochs: int = 5
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    validation_split: float = 0.2
    random_seed: int = 42
    device: str = "cpu"


@dataclass
class MLflowConfig:
    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "spam-bert-classification"
    model_name: str = "spam-bert-classifier"
    artifact_path: str = "model"
    registered_model_name: str = "spam-bert-classifier"


@dataclass
class DataConfig:
    data_path: str = "data/email_spam.csv"
    text_column: str = "text"
    label_column: str = "label"
    train_size: float = 0.8


@dataclass
class Config:
    training: TrainingConfig = field(default_factory=TrainingConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
    data: DataConfig = field(default_factory=DataConfig)
