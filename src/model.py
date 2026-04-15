"""
Model module for spam classification.
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers import (
    BertForSequenceClassification,
    BertTokenizer,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from src.config import Config


class SpamClassifier:
    """Spam classifier wrapper class."""

    def __init__(
        self,
        config: Config,
        model: Optional[PreTrainedModel] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
    ) -> None:
        """
        Initialize spam classifier.

        Args:
            config: Configuration object
            model: Pre-trained model (optional)
            tokenizer: Tokenizer (optional)
        """
        self.config = config
        self.device = torch.device(config.device)

        if tokenizer is None:
            self.tokenizer = BertTokenizer.from_pretrained(config.model.name)
        else:
            self.tokenizer = tokenizer

        if model is None:
            self.model = BertForSequenceClassification.from_pretrained(
                config.model.name,
                num_labels=config.model.num_labels,
            )
        else:
            self.model = model

        self.model.to(self.device)

    def save(self, save_path: str) -> None:
        """
        Save model and tokenizer.

        Args:
            save_path: Path to save model
        """
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)

    @classmethod
    def load(cls, load_path: str, config: Optional[Config] = None) -> "SpamClassifier":
        """
        Load model and tokenizer.

        Args:
            load_path: Path to load model from
            config: Configuration object (optional)

        Returns:
            SpamClassifier instance
        """
        if config is None:
            config = Config()

        tokenizer = BertTokenizer.from_pretrained(load_path)
        model = BertForSequenceClassification.from_pretrained(load_path)

        return cls(config=config, model=model, tokenizer=tokenizer)

    def predict(self, text: str) -> Tuple[int, float]:
        """
        Predict single text.

        Args:
            text: Input text

        Returns:
            Tuple of (predicted_label, confidence)
        """
        self.model.eval()

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.config.model.max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = torch.softmax(outputs.logits, dim=1)
            confidence, predicted = torch.max(probabilities, dim=1)

        return predicted.item(), confidence.item()

    def predict_batch(self, texts: list) -> Tuple[list, list]:
        """
        Predict batch of texts.

        Args:
            texts: List of input texts

        Returns:
            Tuple of (predicted_labels, confidences)
        """
        self.model.eval()

        encodings = self.tokenizer(
            texts,
            add_special_tokens=True,
            max_length=self.config.model.max_seq_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encodings["input_ids"].to(self.device)
        attention_mask = encodings["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = torch.softmax(outputs.logits, dim=1)
            confidences, predicted = torch.max(probabilities, dim=1)

        return predicted.tolist(), confidences.tolist()

    def get_model_signature(self) -> Dict:
        """
        Get model signature for MLflow.

        Returns:
            Dictionary containing model signature
        """
        from mlflow.models.signature import ModelSignature
        from mlflow.types.schema import ColSpec, Schema, DataType

        input_schema = Schema([
            ColSpec(DataType.string, "text"),
        ])

        output_schema = Schema([
            ColSpec(DataType.integer, "label"),
            ColSpec(DataType.double, "confidence"),
        ])

        signature = ModelSignature(inputs=input_schema, outputs=output_schema)

        return {
            "inputs": input_schema,
            "outputs": output_schema,
            "signature": signature,
        }
