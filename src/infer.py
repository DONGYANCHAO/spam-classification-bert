from typing import Optional

import mlflow.pytorch
import torch
from transformers import BertTokenizerFast

from src.config import Config, TrainingConfig
from src.model.model import SpamClassifier


class SpamInference:
    def __init__(
        self,
        model_uri: Optional[str] = None,
        model_path: Optional[str] = None,
        config: Optional[TrainingConfig] = None,
    ):
        self.config = config or TrainingConfig()
        self.tokenizer = BertTokenizerFast.from_pretrained(self.config.model_name)
        self.device = self.config.device

        if model_uri:
            self.model = mlflow.pytorch.load_model(model_uri)
        elif model_path:
            self.model = SpamClassifier(self.config)
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            self.model = SpamClassifier(self.config)

        self.model = self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str, return_proba: bool = False) -> dict:
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.config.max_seq_len,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            _, logits = self.model(input_ids, attention_mask)
            proba = self.model.predict_proba(logits)
            pred = self.model.predict(logits)

        result = {
            "text": text,
            "prediction": "spam" if pred.item() == 1 else "not_spam",
            "prediction_label": pred.item(),
        }

        if return_proba:
            result["probabilities"] = {
                "not_spam": proba[0][0].item(),
                "spam": proba[0][1].item(),
            }

        return result

    def predict_batch(self, texts: list[str], return_proba: bool = False) -> list[dict]:
        return [self.predict(text, return_proba) for text in texts]


def main() -> None:
    infer = SpamInference()

    test_texts = [
        "Congratulations! You've won a free iPhone. Click here to claim now!",
        "Meeting tomorrow at 10 AM to discuss project progress.",
        "Get rich quick! Work from home opportunity earning $5000 per week!",
        "Can we reschedule our lunch meeting to next week?",
    ]

    print("Running inference on test texts...\n")
    results = infer.predict_batch(test_texts, return_proba=True)

    for result in results:
        print(f"Text: {result['text']}")
        print(f"Prediction: {result['prediction']}")
        if "probabilities" in result:
            print(
                f"Confidence: {result['probabilities']['spam']:.2%} spam / {result['probabilities']['not_spam']:.2%} not spam"
            )
        print()


if __name__ == "__main__":
    main()
