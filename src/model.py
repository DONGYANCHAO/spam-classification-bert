"""Model definition and utilities for spam classification."""

import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from transformers import BertForSequenceClassification, BertTokenizer


class SpamClassifier:
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_labels: int = 2,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None

    def load_model(self) -> None:
        self.model = BertForSequenceClassification.from_pretrained(
            self.model_name, num_labels=self.num_labels
        )
        self.model.to(self.device)
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)

    def load_from_checkpoint(self, checkpoint_path: str) -> None:
        if self.model is None:
            self.load_model()
        state_dict = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state_dict)

    def save_model(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def predict(self, text: str, max_len: int = 128) -> Dict[str, Any]:
        self.model.eval()
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()

        return {
            "predicted_class": pred_class,
            "predicted_label": "spam" if pred_class == 1 else "not_spam",
            "probabilities": {
                "not_spam": probs[0][0].item(),
                "spam": probs[0][1].item(),
            },
        }

    def predict_batch(self, texts: list, max_len: int = 128) -> list:
        return [self.predict(text, max_len) for text in texts]


def calculate_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    _, predicted = torch.max(logits, dim=1)
    return (predicted == labels).float().mean().item()
