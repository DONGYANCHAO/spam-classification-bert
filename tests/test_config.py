"""
Tests for configuration module.
"""
import os
from pathlib import Path

import pytest

from src.config import Config, DataConfig, MLflowConfig, ModelConfig, TrainingConfig


class TestConfig:
    """Test configuration classes."""

    def test_model_config_defaults(self):
        """Test ModelConfig default values."""
        config = ModelConfig()
        assert config.name == "bert-base-chinese"
        assert config.max_seq_length == 128
        assert config.num_labels == 2

    def test_training_config_defaults(self):
        """Test TrainingConfig default values."""
        config = TrainingConfig()
        assert config.batch_size == 32
        assert config.learning_rate == 2e-5
        assert config.num_epochs == 3
        assert config.seed == 42

    def test_data_config_defaults(self):
        """Test DataConfig default values."""
        config = DataConfig()
        assert config.train_ratio == 0.8
        assert config.val_ratio == 0.1
        assert config.test_ratio == 0.1

    def test_mlflow_config_defaults(self):
        """Test MLflowConfig default values."""
        config = MLflowConfig()
        assert config.tracking_uri == "http://localhost:5000"
        assert config.experiment_name == "spam-classifier-bert"

    def test_config_from_env(self, monkeypatch, temp_dir):
        """Test Config loading from environment variables."""
        monkeypatch.setenv("MODEL_NAME", "test-model")
        monkeypatch.setenv("MAX_SEQ_LENGTH", "256")
        monkeypatch.setenv("BATCH_SIZE", "16")
        monkeypatch.setenv("LEARNING_RATE", "1e-5")
        monkeypatch.setenv("NUM_EPOCHS", "5")
        monkeypatch.setenv("RANDOM_SEED", "123")
        monkeypatch.setenv("DATA_DIR", str(temp_dir / "data"))
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://test:5000")
        monkeypatch.setenv("USE_CUDA", "false")

        config = Config()

        assert config.model.name == "test-model"
        assert config.model.max_seq_length == 256
        assert config.training.batch_size == 16
        assert config.training.learning_rate == 1e-5
        assert config.training.num_epochs == 5
        assert config.training.seed == 123
        assert config.data.data_dir == temp_dir / "data"
        assert config.mlflow.tracking_uri == "http://test:5000"
        assert config.device == "cpu"

    def test_config_directory_creation(self, temp_dir):
        """Test that Config creates necessary directories."""
        config = Config()
        config.data.data_dir = temp_dir / "test_data"
        config.output_dir = temp_dir / "test_outputs"
        config.model_dir = temp_dir / "test_models"
        config.log_dir = temp_dir / "test_logs"
        config.mlflow.artifact_root = temp_dir / "test_mlruns"

        config._create_directories()

        assert config.data.data_dir.exists()
        assert config.output_dir.exists()
        assert config.model_dir.exists()
        assert config.log_dir.exists()
        assert config.mlflow.artifact_root.exists()

    def test_config_post_init_device(self, monkeypatch):
        """Test device configuration in post_init."""
        monkeypatch.setenv("USE_CUDA", "false")
        config = Config()
        assert config.device == "cpu"
