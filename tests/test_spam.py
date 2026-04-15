"""Unit tests for spam classification."""

import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config, DataConfig, MLflowConfig, TrainingConfig, load_config
from src.dataset import SpamDataset, create_dataloaders, load_and_preprocess_data
from src.model import SpamClassifier, calculate_accuracy


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "title": [
                "Meeting Tomorrow",
                "WINNER!",
                "Project Update",
                "FREE MONEY!!!",
                "Hello",
                "Click here now",
                "Report Q3",
                "Congratulations!!!",
                "Team sync",
                "URGENT: Act now",
            ],
            "text": [
                "Please join the meeting tomorrow at 10am",
                "You have won a prize! Click here",
                "The project status has been updated",
                "Get free money now! Limited offer",
                "Hi, how are you doing?",
                "Click this link immediately for rewards",
                "Q3 financial report is ready",
                "You are our lucky winner! Claim now",
                "Team sync meeting notes attached",
                "Urgent action required! Do not miss",
            ],
            "label": [
                "not spam",
                "spam",
                "not spam",
                "spam",
                "not spam",
                "spam",
                "not spam",
                "spam",
                "not spam",
                "spam",
            ],
        }
    )


@pytest.fixture
def temp_csv(sample_df):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        sample_df.to_csv(f.name, index=False)
        yield f.name
    os.unlink(f.name)


@pytest.fixture
def temp_config():
    config = Config(
        training=TrainingConfig(epochs=1, batch_size=2),
        mlflow=MLflowConfig(tracking_uri="file:///tmp/mlruns"),
        data=DataConfig(),
    )
    return config


class TestConfig:
    def test_config_defaults(self):
        config = Config()
        assert config.training.lr == 2e-5
        assert config.training.batch_size == 16
        assert config.training.epochs == 5
        assert config.mlflow.experiment_name == "spam_classification"

    def test_config_to_yaml(self):
        config = Config()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            config.to_yaml(f.name)
            loaded = Config.from_yaml(f.name)
            assert loaded.training.lr == config.training.lr
            assert loaded.training.batch_size == config.training.batch_size
        os.unlink(f.name)

    def test_training_config_defaults(self):
        tc = TrainingConfig()
        assert tc.lr == 2e-5
        assert tc.batch_size == 16
        assert tc.epochs == 5
        assert tc.max_seq_len == 128
        assert tc.model_name == "bert-base-uncased"

    def test_mlflow_config_defaults(self):
        mc = MLflowConfig()
        assert mc.experiment_name == "spam_classification"
        assert mc.registered_model_name == "spam_bert_classifier"


class TestDataset:
    def test_load_and_preprocess_data(self, temp_csv):
        df, label_encoder, x_train, x_val, y_train, y_val = load_and_preprocess_data(
            temp_csv, test_size=0.2, random_state=42
        )

        assert len(df) == 10
        assert len(x_train) + len(x_val) == 10
        assert set(label_encoder.classes_).issubset({"spam", "not spam"})

    def test_dataset_shape(self, sample_df):
        texts = sample_df["title"] + " " + sample_df["text"]
        labels = pd.Series([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

        assert len(texts) == 10
        assert len(labels) == 10
        assert set(labels.unique()) == {0, 1}


class TestModel:
    def test_spam_classifier_init(self):
        classifier = SpamClassifier(model_name="bert-base-uncased", num_labels=2)
        assert classifier.model_name == "bert-base-uncased"
        assert classifier.num_labels == 2

    def test_calculate_accuracy(self):
        logits = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
        labels = torch.tensor([1, 0, 1])
        acc = calculate_accuracy(logits, labels)
        assert 0 <= acc <= 1
        assert acc == 1.0

    def test_calculate_accuracy_partial(self):
        logits = torch.tensor([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7]])
        labels = torch.tensor([0, 0, 0])
        acc = calculate_accuracy(logits, labels)
        assert 0 <= acc <= 1
        assert acc == pytest.approx(2 / 3, rel=0.01)

    def test_device_selection(self):
        classifier_cpu = SpamClassifier(device="cpu")
        assert classifier_cpu.device == "cpu"


class TestUtils:
    def test_config_load_from_yaml(self):
        config_content = """
training:
  lr: 3.0e-05
  batch_size: 32
  epochs: 10
mlflow:
  experiment_name: test_experiment
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(config_content)
            f.flush()
            config = Config.from_yaml(f.name)
            assert config.training.lr == 3e-5
            assert config.training.batch_size == 32
            assert config.training.epochs == 10
            assert config.mlflow.experiment_name == "test_experiment"
        os.unlink(f.name)

    def test_data_config_defaults(self):
        dc = DataConfig()
        assert dc.data_path == "data/email_spam.csv"
        assert dc.text_column == "text"
        assert dc.label_column == "label"


class TestTraining:
    def test_optimizer_creation(self):
        classifier = SpamClassifier(device="cpu")

        mock_params = [torch.nn.Parameter(torch.randn(10, 10))]
        optimizer = torch.optim.AdamW(mock_params, lr=2e-5)

        assert optimizer is not None
        assert optimizer.param_groups[0]["lr"] == 2e-5

    def test_loss_calculation(self):
        loss_fn = torch.nn.CrossEntropyLoss()
        logits = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
        labels = torch.tensor([1, 0])
        loss = loss_fn(logits, labels)

        assert loss.item() > 0
        assert isinstance(loss.item(), float)
