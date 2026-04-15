"""
Tests for dataset module.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from src.dataset import (
    SpamDataset,
    create_sample_data,
    load_data_from_csv,
    split_data,
)


class TestSpamDataset:
    """Test SpamDataset class."""

    def test_dataset_length(self, dataset, sample_texts):
        """Test dataset length."""
        assert len(dataset) == len(sample_texts)

    def test_dataset_getitem(self, dataset):
        """Test getting item from dataset."""
        item = dataset[0]

        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" in item

        assert isinstance(item["input_ids"], torch.Tensor)
        assert isinstance(item["attention_mask"], torch.Tensor)
        assert isinstance(item["labels"], torch.Tensor)

    def test_dataset_item_shapes(self, dataset, config):
        """Test shapes of dataset items."""
        item = dataset[0]

        assert item["input_ids"].shape == (config.model.max_seq_length,)
        assert item["attention_mask"].shape == (config.model.max_seq_length,)
        assert item["labels"].shape == ()


class TestDataLoading:
    """Test data loading functions."""

    def test_load_data_from_csv(self, sample_csv_file):
        """Test loading data from CSV."""
        texts, labels = load_data_from_csv(sample_csv_file)

        assert len(texts) == 4
        assert len(labels) == 4
        assert all(isinstance(t, str) for t in texts)
        assert all(isinstance(l, int) for l in labels)

    def test_create_sample_data(self, temp_dir):
        """Test creating sample data."""
        output_path = temp_dir / "sample.csv"
        create_sample_data(output_path, n_samples=100, seed=42)

        assert output_path.exists()

        df = pd.read_csv(output_path)
        assert len(df) == 100
        assert "text" in df.columns
        assert "label" in df.columns
        assert set(df["label"].unique()).issubset({0, 1})


class TestDataSplitting:
    """Test data splitting functions."""

    def test_split_data_ratios(self):
        """Test data splitting with correct ratios."""
        texts = [f"text_{i}" for i in range(100)]
        labels = [i % 2 for i in range(100)]

        train_texts, train_labels, val_texts, val_labels, test_texts, test_labels = split_data(
            texts, labels, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42
        )

        assert len(train_texts) == 70
        assert len(val_texts) == 20
        assert len(test_texts) == 10

        assert len(train_labels) == 70
        assert len(val_labels) == 20
        assert len(test_labels) == 10

    def test_split_data_no_overlap(self):
        """Test that splits have no overlapping data."""
        texts = [f"text_{i}" for i in range(100)]
        labels = [i % 2 for i in range(100)]

        train_texts, _, val_texts, _, test_texts, _ = split_data(
            texts, labels, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42
        )

        train_set = set(train_texts)
        val_set = set(val_texts)
        test_set = set(test_texts)

        assert len(train_set & val_set) == 0
        assert len(train_set & test_set) == 0
        assert len(val_set & test_set) == 0

    def test_split_data_reproducibility(self):
        """Test that splitting is reproducible with same seed."""
        texts = [f"text_{i}" for i in range(100)]
        labels = [i % 2 for i in range(100)]

        result1 = split_data(texts, labels, seed=42)
        result2 = split_data(texts, labels, seed=42)

        assert result1[0] == result2[0]  # train_texts
        assert result1[2] == result2[2]  # val_texts
        assert result1[4] == result2[4]  # test_texts

    def test_split_data_invalid_ratios(self):
        """Test that invalid ratios raise assertion error."""
        texts = ["text"] * 10
        labels = [0] * 10

        with pytest.raises(AssertionError):
            split_data(texts, labels, train_ratio=0.5, val_ratio=0.3, test_ratio=0.3)
