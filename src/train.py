"""
Training module for spam classification.
"""
import os
import random
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.optim import AdamW
from transformers import BertForSequenceClassification, BertTokenizer, get_linear_schedule_with_warmup

from src.config import Config
from src.dataset import prepare_datasets
from src.model import SpamClassifier


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(predictions: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """
    Compute evaluation metrics.

    Args:
        predictions: Predicted labels
        labels: True labels

    Returns:
        Dictionary of metrics
    """
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average="binary")
    recall = recall_score(labels, predictions, average="binary")
    f1 = f1_score(labels, predictions, average="binary")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    class_names: list = None,
) -> None:
    """
    Plot and save confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        output_path: Path to save plot
        class_names: Class names
    """
    if class_names is None:
        class_names = ["Ham", "Spam"]

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    device: torch.device,
    max_grad_norm: float,
) -> float:
    """
    Train for one epoch.

    Args:
        model: Model to train
        dataloader: Training data loader
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to use
        max_grad_norm: Maximum gradient norm for clipping

    Returns:
        Average loss
    """
    model.train()
    total_loss = 0
    total_steps = 0

    progress_bar = tqdm(dataloader, desc="Training")
    for batch in progress_bar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        loss = outputs.loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        total_steps += 1

        progress_bar.set_postfix({"loss": loss.item()})

    return total_loss / total_steps


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate model.

    Args:
        model: Model to evaluate
        dataloader: Evaluation data loader
        device: Device to use

    Returns:
        Tuple of (average_loss, predictions, labels)
    """
    model.eval()
    total_loss = 0
    total_steps = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            loss = outputs.loss
            logits = outputs.logits

            total_loss += loss.item()
            total_steps += 1

            predictions = torch.argmax(logits, dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / total_steps
    return avg_loss, np.array(all_predictions), np.array(all_labels)


def train(
    config: Config,
    data_file: Optional[Path] = None,
    run_name: Optional[str] = None,
) -> SpamClassifier:
    """
    Train spam classifier.

    Args:
        config: Configuration object
        data_file: Path to data file (optional)
        run_name: MLflow run name (optional)

    Returns:
        Trained SpamClassifier instance
    """
    set_seed(config.training.seed)

    os.environ["MLFLOW_TRACKING_URI"] = config.mlflow.tracking_uri
    mlflow.set_experiment(config.mlflow.experiment_name)

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "model_name": config.model.name,
            "max_seq_length": config.model.max_seq_length,
            "batch_size": config.training.batch_size,
            "learning_rate": config.training.learning_rate,
            "num_epochs": config.training.num_epochs,
            "warmup_ratio": config.training.warmup_ratio,
            "weight_decay": config.training.weight_decay,
            "seed": config.training.seed,
        })

        tokenizer = BertTokenizer.from_pretrained(config.model.name)

        print("Preparing datasets...")
        train_dataset, val_dataset, test_dataset = prepare_datasets(config, tokenizer, data_file)

        train_loader = DataLoader(
            train_dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
        )

        model = BertForSequenceClassification.from_pretrained(
            config.model.name,
            num_labels=config.model.num_labels,
        )
        device = torch.device(config.device)
        model.to(device)

        total_steps = len(train_loader) * config.training.num_epochs
        warmup_steps = int(total_steps * config.training.warmup_ratio)

        optimizer = AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        best_val_f1 = 0
        patience_counter = 0
        best_model_path = config.output_dir / "best_model"

        print(f"\nStarting training for {config.training.num_epochs} epochs...")
        print(f"Device: {device}")
        print(f"Total training steps: {total_steps}")
        print(f"Warmup steps: {warmup_steps}\n")

        for epoch in range(config.training.num_epochs):
            print(f"\nEpoch {epoch + 1}/{config.training.num_epochs}")

            train_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                device,
                config.training.max_grad_norm,
            )

            val_loss, val_preds, val_labels = evaluate(model, val_loader, device)
            val_metrics = compute_metrics(val_preds, val_labels)

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"Val Precision: {val_metrics['precision']:.4f}")
            print(f"Val Recall: {val_metrics['recall']:.4f}")
            print(f"Val F1: {val_metrics['f1']:.4f}")

            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
            }, step=epoch)

            if val_metrics["f1"] > best_val_f1:
                best_val_f1 = val_metrics["f1"]
                patience_counter = 0

                model.save_pretrained(best_model_path)
                tokenizer.save_pretrained(best_model_path)
                print(f"New best model saved with F1: {best_val_f1:.4f}")
            else:
                patience_counter += 1
                print(f"No improvement. Patience: {patience_counter}/{config.training.early_stopping_patience}")

            if patience_counter >= config.training.early_stopping_patience:
                print(f"\nEarly stopping triggered after epoch {epoch + 1}")
                break

        print("\n" + "=" * 50)
        print("Training completed. Evaluating best model on test set...")
        print("=" * 50)

        model = BertForSequenceClassification.from_pretrained(best_model_path)
        model.to(device)

        test_loss, test_preds, test_labels = evaluate(model, test_loader, device)
        test_metrics = compute_metrics(test_preds, test_labels)

        print(f"\nTest Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test Precision: {test_metrics['precision']:.4f}")
        print(f"Test Recall: {test_metrics['recall']:.4f}")
        print(f"Test F1: {test_metrics['f1']:.4f}")

        mlflow.log_metrics({
            "test_loss": test_loss,
            "test_accuracy": test_metrics["accuracy"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
        })

        cm_path = config.output_dir / "confusion_matrix.png"
        plot_confusion_matrix(test_labels, test_preds, cm_path)
        mlflow.log_artifact(str(cm_path))

        classifier = SpamClassifier(config=config, model=model, tokenizer=tokenizer)

        # Get model signature for MLflow
        signature_info = classifier.get_model_signature()

        model_info = mlflow.pytorch.log_model(
            model,
            artifact_path="model",
            registered_model_name=config.mlflow.registered_model_name,
            signature=signature_info["signature"],
        )

        print(f"\nModel logged to MLflow with URI: {model_info.model_uri}")

        return classifier


def main() -> None:
    """Main training function."""
    config = Config()
    classifier = train(config)

    final_model_path = config.model_dir / "final_model"
    classifier.save(str(final_model_path))
    print(f"\nFinal model saved to: {final_model_path}")


if __name__ == "__main__":
    main()
