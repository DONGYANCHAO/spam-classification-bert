"""
Pytest configuration and fixtures.
"""
import tempfile
from pathlib import Path

import pytest
import torch
from transformers import BertForSequenceClassification, BertTokenizer

from src.config import Config
from src.dataset import SpamDataset
from src.model import SpamClassifier


@pytest.fixture
def temp_dir():
    """Create temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def config():
    """Create test configuration."""
    config = Config()
    config.model.name = "bert-base-chinese"
    config.model.max_seq_length = 32
    config.training.batch_size = 2
    config.training.num_epochs = 1
    config.device = "cpu"
    return config


@pytest.fixture
def sample_texts():
    """Sample texts for testing."""
    return [
        "这是一条测试消息",
        "恭喜您中奖了！",
        "明天下午开会",
    ]


@pytest.fixture
def sample_labels():
    """Sample labels for testing."""
    return [0, 1, 0]


@pytest.fixture
def tokenizer(config):
    """Create tokenizer."""
    return BertTokenizer.from_pretrained(config.model.name)


@pytest.fixture
def dataset(sample_texts, sample_labels, tokenizer, config):
    """Create dataset."""
    return SpamDataset(
        sample_texts,
        sample_labels,
        tokenizer,
        max_length=config.model.max_seq_length,
    )


@pytest.fixture
def model(config):
    """Create model."""
    return BertForSequenceClassification.from_pretrained(
        config.model.name,
        num_labels=config.model.num_labels,
    )


@pytest.fixture
def classifier(config, model, tokenizer):
    """Create classifier."""
    return SpamClassifier(config=config, model=model, tokenizer=tokenizer)


@pytest.fixture
def sample_csv_file(temp_dir):
    """Create sample CSV file."""
    import pandas as pd

    df = pd.DataFrame({
        "text": ["测试消息1", "测试消息2", "测试消息3", "测试消息4"],
        "label": [0, 1, 0, 1],
    })
    file_path = temp_dir / "test_data.csv"
    df.to_csv(file_path, index=False)
    return file_path
