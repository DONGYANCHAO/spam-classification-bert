"""
Configuration module for spam classifier.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str = "bert-base-chinese"
    max_seq_length: int = 128
    num_labels: int = 2


@dataclass
class TrainingConfig:
    """Training configuration."""
    batch_size: int = 32
    learning_rate: float = 2e-5
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 3
    seed: int = 42


@dataclass
class DataConfig:
    """Data configuration."""
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    data_dir: Path = field(default_factory=lambda: Path("./data"))


@dataclass
class MLflowConfig:
    """MLflow configuration."""
    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "spam-classifier-bert"
    artifact_root: Path = field(default_factory=lambda: Path("./mlruns"))
    registered_model_name: str = "spam-classifier"


@dataclass
class Config:
    """Main configuration class."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)

    output_dir: Path = field(default_factory=lambda: Path("./outputs"))
    model_dir: Path = field(default_factory=lambda: Path("./models"))
    log_dir: Path = field(default_factory=lambda: Path("./logs"))

    use_cuda: bool = False
    device: str = "cpu"

    def __post_init__(self) -> None:
        """Initialize from environment variables."""
        self.model.name = os.getenv("MODEL_NAME", self.model.name)
        self.model.max_seq_length = int(os.getenv("MAX_SEQ_LENGTH", self.model.max_seq_length))

        self.training.batch_size = int(os.getenv("BATCH_SIZE", self.training.batch_size))
        self.training.learning_rate = float(os.getenv("LEARNING_RATE", self.training.learning_rate))
        self.training.num_epochs = int(os.getenv("NUM_EPOCHS", self.training.num_epochs))
        self.training.seed = int(os.getenv("RANDOM_SEED", self.training.seed))

        self.data.data_dir = Path(os.getenv("DATA_DIR", self.data.data_dir))

        self.mlflow.tracking_uri = os.getenv("MLFLOW_TRACKING_URI", self.mlflow.tracking_uri)
        self.mlflow.experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", self.mlflow.experiment_name)
        self.mlflow.artifact_root = Path(os.getenv("MLFLOW_ARTIFACT_ROOT", self.mlflow.artifact_root))

        self.output_dir = Path(os.getenv("OUTPUT_DIR", self.output_dir))
        self.model_dir = Path(os.getenv("MODEL_DIR", self.model_dir))
        self.log_dir = Path(os.getenv("LOG_DIR", self.log_dir))

        self.use_cuda = os.getenv("USE_CUDA", "false").lower() == "true"
        if self.use_cuda:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cpu"

        self._create_directories()

    def _create_directories(self) -> None:
        """Create necessary directories."""
        self.data.data_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.mlflow.artifact_root.mkdir(parents=True, exist_ok=True)
