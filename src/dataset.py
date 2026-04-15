"""
Dataset module for spam classification.
"""
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from src.config import Config


class SpamDataset(Dataset):
    """Spam classification dataset."""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 128,
    ) -> None:
        """
        Initialize dataset.

        Args:
            texts: List of text samples
            labels: List of labels (0: ham, 1: spam)
            tokenizer: Tokenizer for text encoding
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single item."""
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def load_data_from_csv(
    file_path: Union[str, Path],
    text_column: str = "text",
    label_column: str = "label",
) -> Tuple[List[str], List[int]]:
    """
    Load data from CSV file.

    Args:
        file_path: Path to CSV file
        text_column: Name of text column
        label_column: Name of label column

    Returns:
        Tuple of (texts, labels)
    """
    df = pd.read_csv(file_path)
    texts = df[text_column].astype(str).tolist()
    labels = df[label_column].astype(int).tolist()
    return texts, labels


def create_sample_data(
    output_path: Union[str, Path],
    n_samples: int = 1000,
    seed: int = 42,
) -> None:
    """
    Create sample spam dataset for testing.

    Args:
        output_path: Output file path
        n_samples: Number of samples to generate
        seed: Random seed
    """
    random.seed(seed)

    spam_templates = [
        "恭喜您中奖了！请回复领取奖金",
        "限时优惠，立即购买享受50%折扣",
        "您的账户存在异常，请立即验证",
        "免费赠送iPhone，先到先得",
        "贷款秒批，无抵押无担保",
        "点击链接领取红包",
        "恭喜您获得免费旅游机会",
        "您的快递已到达，请支付运费",
        "VIP会员限时特价",
        "邀请好友赚取现金奖励",
    ]

    ham_templates = [
        "明天下午三点开会，请准时参加",
        "这份报告需要修改一下",
        "周末一起去吃饭吧",
        "项目进度怎么样了",
        "请查收附件中的文档",
        "谢谢您的帮助",
        "明天见",
        "这个方案我觉得可以",
        "请回复确认收到邮件",
        "会议记录已经发送给大家",
    ]

    texts = []
    labels = []

    for _ in range(n_samples // 2):
        texts.append(random.choice(spam_templates))
        labels.append(1)

    for _ in range(n_samples // 2):
        texts.append(random.choice(ham_templates))
        labels.append(0)

    combined = list(zip(texts, labels))
    random.shuffle(combined)
    texts, labels = zip(*combined)

    df = pd.DataFrame({"text": texts, "label": labels})
    df.to_csv(output_path, index=False)


def split_data(
    texts: List[str],
    labels: List[int],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """
    Split data into train/val/test sets.

    Args:
        texts: List of texts
        labels: List of labels
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed

    Returns:
        Tuple of (train_texts, train_labels, val_texts, val_labels, test_texts, test_labels)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=(1 - train_ratio), random_state=seed, stratify=labels
    )

    val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=(1 - val_ratio_adjusted), random_state=seed, stratify=temp_labels
    )

    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


def prepare_datasets(
    config: Config,
    tokenizer: PreTrainedTokenizer,
    data_file: Optional[Path] = None,
) -> Tuple[SpamDataset, SpamDataset, SpamDataset]:
    """
    Prepare train/val/test datasets.

    Args:
        config: Configuration object
        tokenizer: Tokenizer instance
        data_file: Path to data file (optional)

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    if data_file is None:
        data_file = config.data.data_dir / "spam_data.csv"

    if not data_file.exists():
        print(f"Data file not found: {data_file}")
        print("Creating sample data...")
        create_sample_data(data_file, n_samples=1000, seed=config.training.seed)

    texts, labels = load_data_from_csv(data_file)

    train_texts, train_labels, val_texts, val_labels, test_texts, test_labels = split_data(
        texts,
        labels,
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
        test_ratio=config.data.test_ratio,
        seed=config.training.seed,
    )

    train_dataset = SpamDataset(
        train_texts,
        train_labels,
        tokenizer,
        max_length=config.model.max_seq_length,
    )
    val_dataset = SpamDataset(
        val_texts,
        val_labels,
        tokenizer,
        max_length=config.model.max_seq_length,
    )
    test_dataset = SpamDataset(
        test_texts,
        test_labels,
        tokenizer,
        max_length=config.model.max_seq_length,
    )

    return train_dataset, val_dataset, test_dataset
