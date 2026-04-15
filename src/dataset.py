"""Dataset and DataLoader utilities for spam classification."""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer


class SpamDataset(Dataset):
    def __init__(
        self,
        texts: pd.Series,
        labels: pd.Series,
        tokenizer: BertTokenizer,
        max_len: int = 128,
    ):
        self.texts = texts.reset_index(drop=True)
        self.labels = labels.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(
            str(self.texts.iloc[idx]),
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(self.labels.iloc[idx], dtype=torch.long),
        }


def load_and_preprocess_data(
    data_path: str,
    title_column: str = "title",
    text_column: str = "text",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, LabelEncoder, pd.Series, pd.Series, pd.Series, pd.Series]:
    df = pd.read_csv(data_path)

    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df.iloc[:, -1])

    df["combined_text"] = df[title_column].astype(str) + " " + df[text_column].astype(str)

    x_train, x_val, y_train, y_val = train_test_split(
        df["combined_text"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )

    return df, label_encoder, x_train, x_val, y_train, y_val


def create_dataloaders(
    x_train: pd.Series,
    x_val: pd.Series,
    y_train: pd.Series,
    y_val: pd.Series,
    tokenizer: BertTokenizer,
    batch_size: int = 16,
    max_len: int = 128,
) -> Tuple[DataLoader, DataLoader]:
    train_dataset = SpamDataset(x_train, y_train, tokenizer, max_len)
    val_dataset = SpamDataset(x_val, y_val, tokenizer, max_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    return train_loader, val_loader
