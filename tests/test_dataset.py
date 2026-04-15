import pytest
import torch
from transformers import BertTokenizerFast

from src.config import TrainingConfig
from src.data.dataset import SpamDataset, create_sample_data, load_and_prepare_data


@pytest.fixture
def sample_texts():
    return [
        "This is a normal email",
        "Free money! Click here now!",
    ]


@pytest.fixture
def sample_labels():
    return [0, 1]


@pytest.fixture
def tokenizer():
    return BertTokenizerFast.from_pretrained("bert-base-uncased")


@pytest.fixture
def config():
    return TrainingConfig(max_seq_len=64)


def test_spam_dataset_length(sample_texts, sample_labels, tokenizer, config):
    dataset = SpamDataset(sample_texts, sample_labels, tokenizer, config.max_seq_len)
    assert len(dataset) == 2


def test_spam_dataset_getitem(sample_texts, sample_labels, tokenizer, config):
    dataset = SpamDataset(sample_texts, sample_labels, tokenizer, config.max_seq_len)
    item = dataset[0]

    assert "input_ids" in item
    assert "attention_mask" in item
    assert "labels" in item
    assert isinstance(item["input_ids"], torch.Tensor)
    assert isinstance(item["attention_mask"], torch.Tensor)
    assert isinstance(item["labels"], torch.Tensor)
    assert item["input_ids"].shape == (config.max_seq_len,)
    assert item["attention_mask"].shape == (config.max_seq_len,)


def test_create_sample_data(tmp_path):
    output_path = str(tmp_path / "email_spam.csv")
    create_sample_data(output_path)

    import os
    import pandas as pd

    assert os.path.exists(output_path)
    df = pd.read_csv(output_path)
    assert "text" in df.columns
    assert "label" in df.columns
    assert len(df) > 0


def test_load_and_prepare_data(tmp_path, config):
    data_path = str(tmp_path / "email_spam.csv")
    create_sample_data(data_path)

    train_dataset, val_dataset = load_and_prepare_data(data_path, config)

    assert len(train_dataset) > 0
    assert len(val_dataset) > 0
    assert isinstance(train_dataset, SpamDataset)
    assert isinstance(val_dataset, SpamDataset)
