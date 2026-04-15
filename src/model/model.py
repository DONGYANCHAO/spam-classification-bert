import torch
import torch.nn as nn
from transformers import BertForSequenceClassification

from src.config import TrainingConfig


class SpamClassifier(nn.Module):
    def __init__(self, config: TrainingConfig):
        super().__init__()
        self.config = config
        self.bert = BertForSequenceClassification.from_pretrained(
            config.model_name,
            num_labels=2,
            output_attentions=False,
            output_hidden_states=False,
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.bert(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels, return_dict=True
        )

        logits = outputs.logits
        loss = outputs.loss if labels is not None else None

        return loss, logits

    def predict(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.argmax(logits, dim=1)

    def predict_proba(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits, dim=1)


def create_model(config: TrainingConfig) -> SpamClassifier:
    return SpamClassifier(config)
