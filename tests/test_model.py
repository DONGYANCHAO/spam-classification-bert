"""
Tests for model module.
"""
import tempfile
from pathlib import Path

import pytest
import torch

from src.model import SpamClassifier


class TestSpamClassifier:
    """Test SpamClassifier class."""

    def test_classifier_initialization(self, classifier, config):
        """Test classifier initialization."""
        assert classifier.config == config
        assert classifier.tokenizer is not None
        assert classifier.model is not None

    def test_classifier_device(self, classifier):
        """Test classifier device."""
        device = torch.device(classifier.device)
        assert classifier.model.device.type == device.type

    def test_predict_single(self, classifier):
        """Test single text prediction."""
        text = "这是一条测试消息"
        label, confidence = classifier.predict(text)

        assert isinstance(label, int)
        assert label in [0, 1]
        assert isinstance(confidence, float)
        assert 0 <= confidence <= 1

    def test_predict_batch(self, classifier):
        """Test batch prediction."""
        texts = ["消息1", "消息2", "消息3"]
        labels, confidences = classifier.predict_batch(texts)

        assert len(labels) == len(texts)
        assert len(confidences) == len(texts)
        assert all(isinstance(l, int) for l in labels)
        assert all(isinstance(c, float) for c in confidences)
        assert all(l in [0, 1] for l in labels)
        assert all(0 <= c <= 1 for c in confidences)

    def test_save_and_load(self, classifier, temp_dir):
        """Test saving and loading classifier."""
        save_path = temp_dir / "test_model"
        classifier.save(str(save_path))

        assert save_path.exists()
        assert (save_path / "config.json").exists()
        assert (save_path / "pytorch_model.bin").exists() or (save_path / "model.safetensors").exists()

        loaded_classifier = SpamClassifier.load(str(save_path), config=classifier.config)

        assert loaded_classifier.tokenizer is not None
        assert loaded_classifier.model is not None

    def test_prediction_consistency(self, classifier):
        """Test that predictions are consistent."""
        text = "测试消息"

        classifier.model.eval()
        with torch.no_grad():
            label1, conf1 = classifier.predict(text)
            label2, conf2 = classifier.predict(text)

        assert label1 == label2
        assert abs(conf1 - conf2) < 1e-6

    def test_get_model_signature(self, classifier):
        """Test getting model signature."""
        signature = classifier.get_model_signature()

        assert "inputs" in signature
        assert "outputs" in signature
        assert "signature" in signature
