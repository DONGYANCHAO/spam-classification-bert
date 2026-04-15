"""
Prediction module for spam classification.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

from src.config import Config
from src.model import SpamClassifier


def predict_single(classifier: SpamClassifier, text: str) -> dict:
    """
    Predict single text.

    Args:
        classifier: SpamClassifier instance
        text: Input text

    Returns:
        Prediction result dictionary
    """
    label, confidence = classifier.predict(text)

    label_map = {0: "ham", 1: "spam"}
    result = {
        "text": text,
        "label": label_map.get(label, "unknown"),
        "label_id": label,
        "confidence": round(confidence, 4),
    }

    return result


def predict_batch(
    classifier: SpamClassifier,
    texts: List[str],
) -> List[dict]:
    """
    Predict batch of texts.

    Args:
        classifier: SpamClassifier instance
        texts: List of input texts

    Returns:
        List of prediction results
    """
    labels, confidences = classifier.predict_batch(texts)

    label_map = {0: "ham", 1: "spam"}
    results = []
    for text, label, confidence in zip(texts, labels, confidences):
        results.append({
            "text": text,
            "label": label_map.get(label, "unknown"),
            "label_id": label,
            "confidence": round(confidence, 4),
        })

    return results


def predict_from_file(
    classifier: SpamClassifier,
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    text_column: str = "text",
) -> List[dict]:
    """
    Predict from file.

    Args:
        classifier: SpamClassifier instance
        input_path: Input file path (CSV or JSON)
        output_path: Output file path (optional)
        text_column: Text column name for CSV files

    Returns:
        List of prediction results
    """
    input_path = Path(input_path)

    if input_path.suffix == ".csv":
        df = pd.read_csv(input_path)
        texts = df[text_column].astype(str).tolist()
    elif input_path.suffix == ".json":
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            texts = [item.get(text_column, item.get("text", "")) for item in data]
        else:
            texts = [data.get(text_column, data.get("text", ""))]
    elif input_path.suffix == ".jsonl":
        texts = []
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                texts.append(data.get(text_column, data.get("text", "")))
    else:
        raise ValueError(f"Unsupported file format: {input_path.suffix}")

    results = predict_batch(classifier, texts)

    if output_path:
        output_path = Path(output_path)
        if output_path.suffix == ".csv":
            df = pd.DataFrame(results)
            df.to_csv(output_path, index=False)
        elif output_path.suffix == ".json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
        elif output_path.suffix == ".jsonl":
            with open(output_path, "w", encoding="utf-8") as f:
                for result in results:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"Results saved to: {output_path}")

    return results


def main() -> None:
    """Main prediction function."""
    parser = argparse.ArgumentParser(description="Spam Classification Prediction")
    parser.add_argument(
        "--model-path",
        type=str,
        default="./models/final_model",
        help="Path to trained model",
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Single text to predict",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        help="Input file path (CSV/JSON/JSONL)",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        help="Output file path",
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default="text",
        help="Text column name for CSV files",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to config file",
    )

    args = parser.parse_args()

    config = Config()
    if args.config:
        import yaml
        with open(args.config, "r") as f:
            config_dict = yaml.safe_load(f)

    print(f"Loading model from: {args.model_path}")
    classifier = SpamClassifier.load(args.model_path, config=config)

    if args.text:
        result = predict_single(classifier, args.text)
        print(json.dumps(result, ensure_ascii=False, indent=2))

    elif args.input_file:
        results = predict_from_file(
            classifier,
            args.input_file,
            args.output_file,
            args.text_column,
        )
        if not args.output_file:
            print(json.dumps(results, ensure_ascii=False, indent=2))

    else:
        print("Please provide either --text or --input-file")
        sys.exit(1)


if __name__ == "__main__":
    main()
