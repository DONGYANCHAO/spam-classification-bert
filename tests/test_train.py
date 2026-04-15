"""
Tests for training module.
"""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.train import (
    compute_metrics,
    evaluate,
    set_seed,
    train_epoch,
)


class TestSetSeed:
    """Test set_seed function."""

    def test_set_seed_reproducibility(self):
        """Test that set_seed makes operations reproducible."""
        set_seed(42)
        rand1 = np.random.random()

        set_seed(42)
        rand2 = np.random.random()

        assert rand1 == rand2


class TestComputeMetrics:
    """Test compute_metrics function."""

    def test_compute_metrics_basic(self):
        """Test basic metric computation."""
        predictions = np.array([0, 1, 0, 1, 0])
        labels = np.array([0, 1, 0, 0, 1])

        metrics = compute_metrics(predictions, labels)

        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics

        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["f1"] <= 1

    def test_compute_metrics_perfect_prediction(self):
        """Test metrics with perfect predictions."""
        labels = np.array([0, 1, 0, 1, 0])
        predictions = labels.copy()

        metrics = compute_metrics(predictions, labels)

        assert metrics["accuracy"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0


class TestEvaluate:
    """Test evaluate function."""

    def test_evaluate_returns_tuple(self, model, dataset, config):
        """Test that evaluate returns correct types."""
        dataloader = DataLoader(dataset, batch_size=2)
        device = torch.device(config.device)
        model.to(device)

        loss, predictions, labels = evaluate(model, dataloader, device)

        assert isinstance(loss, float)
        assert isinstance(predictions, np.ndarray)
        assert isinstance(labels, np.ndarray)
        assert len(predictions) == len(labels)


class TestTrainEpoch:
    """Test train_epoch function."""

    def test_train_epoch_returns_loss(self, model, dataset, config):
        """Test that train_epoch returns a loss value."""
        from transformers import AdamW, get_linear_schedule_with_warmup

        dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
        device = torch.device(config.device)
        model.to(device)

        optimizer = AdamW(model.parameters(), lr=1e-5)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=1,
        )

        loss = train_epoch(model, dataloader, optimizer, scheduler, device, 1.0)

        assert isinstance(loss, float)
        assert loss >= 0
