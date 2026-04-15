import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import BertTokenizerFast

from src.config import TrainingConfig


class SpamDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: BertTokenizerFast,
        max_seq_len: int = 128,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_seq_len,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def create_sample_data(output_path: str = "data/email_spam.csv") -> None:
    data = {
        "text": [
            "Congratulations! You've won a free iPhone. Click here to claim now!",
            "URGENT: Your bank account needs verification. Provide your password.",
            "Get rich quick! Work from home opportunity earning $5000 per week!",
            "Cheap viagra and cialis available without prescription.",
            "You have inherited $10 million from a distant relative.",
            "Meeting tomorrow at 10 AM to discuss project progress.",
            "Your Amazon order has been shipped and will arrive Friday.",
            "Please review the attached document and provide feedback.",
            "Happy birthday! Hope you have a wonderful celebration.",
            "Can we reschedule our lunch meeting to next week?",
            "FREE Bitcoin giveaway! Just send us your wallet address.",
            "You are pre-approved for a $50,000 loan with 0% interest.",
            "Hot singles in your area want to chat right now!",
            "Your computer has a virus. Download our antivirus software now.",
            "Team dinner this Friday at 7 PM at the Italian restaurant.",
            "Reminder: Doctor appointment scheduled for Monday 2 PM.",
            "Invoice #12345 has been paid. Thank you for your business.",
            "Weekly team meeting agenda attached for tomorrow.",
            "WINNER! Claim your free vacation package today!",
            "Your Netflix subscription payment failed, update billing.",
        ],
        "label": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1],
    }

    import os

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame(data).to_csv(output_path, index=False)


def load_and_prepare_data(
    data_path: str, config: TrainingConfig
) -> tuple[SpamDataset, SpamDataset]:
    import os

    if not os.path.exists(data_path):
        create_sample_data(data_path)

    df = pd.read_csv(data_path)
    texts = df["text"].tolist()
    labels = df["label"].tolist()

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts,
        labels,
        test_size=config.validation_split,
        random_state=config.random_seed,
        stratify=labels,
    )

    tokenizer = BertTokenizerFast.from_pretrained(config.model_name)

    train_dataset = SpamDataset(train_texts, train_labels, tokenizer, config.max_seq_len)
    val_dataset = SpamDataset(val_texts, val_labels, tokenizer, config.max_seq_len)

    return train_dataset, val_dataset
