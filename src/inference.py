"""Inference script for spam classification."""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import torch
from transformers import BertForSequenceClassification, BertTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import SpamClassifier


def load_model_for_inference(model_path: str, device: str = None) -> SpamClassifier:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    classifier = SpamClassifier(device=device)

    if os.path.isdir(model_path):
        classifier.model = BertForSequenceClassification.from_pretrained(model_path)
        classifier.tokenizer = BertTokenizer.from_pretrained(model_path)
        classifier.model.to(classifier.device)
    elif model_path.endswith(".pth"):
        classifier.load_model()
        classifier.load_from_checkpoint(model_path)
    else:
        raise ValueError(f"Invalid model path: {model_path}")

    return classifier


def predict_single(classifier: SpamClassifier, text: str, max_len: int = 128) -> Dict[str, Any]:
    return classifier.predict(text, max_len)


def predict_batch(
    classifier: SpamClassifier, texts: List[str], max_len: int = 128
) -> List[Dict[str, Any]]:
    return classifier.predict_batch(texts, max_len)


def main():
    parser = argparse.ArgumentParser(description="Run inference on spam classification model")
    parser.add_argument(
        "--model-path", type=str, required=True, help="Path to model checkpoint or directory"
    )
    parser.add_argument("--text", type=str, default=None, help="Single text to classify")
    parser.add_argument(
        "--input-file", type=str, default=None, help="File with texts to classify (one per line)"
    )
    parser.add_argument("--output-file", type=str, default=None, help="Output file for predictions")
    parser.add_argument("--max-seq-len", type=int, default=128, help="Maximum sequence length")
    args = parser.parse_args()

    classifier = load_model_for_inference(args.model_path)

    if args.text:
        result = predict_single(classifier, args.text, args.max_seq_len)
        print(f"Text: {args.text[:100]}...")
        print(f"Prediction: {result['predicted_label']}")
        print(f"Probabilities: {result['probabilities']}")
        return

    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]

        results = predict_batch(classifier, texts, args.max_seq_len)

        output_lines = []
        for text, result in zip(texts, results):
            line = f"{result['predicted_label']}\t{text}"
            output_lines.append(line)
            print(f"[{result['predicted_label']}] {text[:80]}...")

        if args.output_file:
            with open(args.output_file, "w", encoding="utf-8") as f:
                f.write("\n".join(output_lines))
            print(f"\nResults saved to: {args.output_file}")

        return

    print("Please provide --text or --input-file argument")


if __name__ == "__main__":
    main()
