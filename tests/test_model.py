import pytest
import torch

from src.config import TrainingConfig
from src.model.model import SpamClassifier, create_model


@pytest.fixture
def config():
    return TrainingConfig()


@pytest.fixture
def model(config):
    return create_model(config)


def test_create_model(config):
    model = create_model(config)
    assert isinstance(model, SpamClassifier)


def test_model_forward(model, config):
    batch_size = 2
    seq_len = config.max_seq_len

    input_ids = torch.randint(0, 30522, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len))
    labels = torch.randint(0, 2, (batch_size,))

    loss, logits = model(input_ids, attention_mask, labels)

    assert loss is not None
    assert isinstance(loss, torch.Tensor)
    assert logits.shape == (batch_size, 2)


def test_model_forward_without_labels(model, config):
    batch_size = 2
    seq_len = config.max_seq_len

    input_ids = torch.randint(0, 30522, (batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len))

    loss, logits = model(input_ids, attention_mask)

    assert loss is None
    assert logits.shape == (batch_size, 2)


def test_model_predict(model):
    logits = torch.tensor([[2.0, 0.5], [0.3, 1.8]])
    preds = model.predict(logits)

    assert preds.shape == (2,)
    assert preds[0].item() == 0
    assert preds[1].item() == 1


def test_model_predict_proba(model):
    logits = torch.tensor([[2.0, 0.5], [0.3, 1.8]])
    proba = model.predict_proba(logits)

    assert proba.shape == (2, 2)
    assert torch.allclose(proba.sum(dim=1), torch.tensor([1.0, 1.0]))
    assert (proba >= 0).all()
    assert (proba <= 1).all()
