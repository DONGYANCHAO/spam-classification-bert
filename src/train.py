"""Training script with MLflow integration for spam classification."""

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR
from transformers import get_linear_schedule_with_warmup

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import seaborn as sns
from mlflow.models.signature import infer_signature

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config, load_config
from src.dataset import create_dataloaders, load_and_preprocess_data
from src.model import SpamClassifier, calculate_accuracy


def plot_confusion_matrix(y_true, y_pred, labels, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path


def plot_training_curves(history, save_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["train_loss"], "b-o", label="Train")
    ax1.plot(epochs, history["val_loss"], "r-o", label="Validation")
    ax1.set_title("Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, history["train_acc"], "b-o", label="Train")
    ax2.plot(epochs, history["val_acc"], "r-o", label="Validation")
    ax2.set_title("Accuracy per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path


def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    total_acc = 0

    for batch in dataloader:
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss

        total_loss += loss.item()
        total_acc += calculate_accuracy(outputs.logits, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

    return total_loss / len(dataloader), total_acc / len(dataloader)


def validate_epoch(model, dataloader, device):
    model.eval()
    total_loss = 0
    total_acc = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            total_acc += calculate_accuracy(outputs.logits, labels)

            _, preds = torch.max(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return (
        total_loss / len(dataloader),
        total_acc / len(dataloader),
        np.array(all_preds),
        np.array(all_labels),
    )


def train(config: Config, output_dir: str = "outputs"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("mlruns", exist_ok=True)

    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df, label_encoder, x_train, x_val, y_train, y_val = load_and_preprocess_data(
        config.data.data_path,
        title_column=config.data.title_column,
        text_column=config.data.text_column,
        test_size=config.training.train_test_split,
        random_state=config.training.random_seed,
    )

    print(f"Dataset size: {len(df)}")
    print(f"Train size: {len(x_train)} | Val size: {len(x_val)}")
    print(f"Classes: {dict(enumerate(label_encoder.classes_))}")

    classifier = SpamClassifier(
        model_name=config.training.model_name,
        num_labels=config.training.num_labels,
        device=str(device),
    )
    classifier.load_model()

    train_loader, val_loader = create_dataloaders(
        x_train,
        x_val,
        y_train,
        y_val,
        classifier.tokenizer,
        batch_size=config.training.batch_size,
        max_len=config.training.max_seq_len,
    )

    optimizer = AdamW(classifier.model.parameters(), lr=config.training.lr)

    total_steps = len(train_loader) * config.training.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=total_steps
    )

    best_val_f1 = 0
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    run_name = config.mlflow.run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "learning_rate": config.training.lr,
                "batch_size": config.training.batch_size,
                "epochs": config.training.epochs,
                "max_seq_len": config.training.max_seq_len,
                "model_name": config.training.model_name,
                "random_seed": config.training.random_seed,
            }
        )

        for epoch in range(config.training.epochs):
            train_loss, train_acc = train_epoch(
                classifier.model, train_loader, optimizer, scheduler, device
            )
            val_loss, val_acc, val_preds, val_labels = validate_epoch(
                classifier.model, val_loader, device
            )

            val_precision = precision_score(val_labels, val_preds, average="weighted")
            val_recall = recall_score(val_labels, val_preds, average="weighted")
            val_f1 = f1_score(val_labels, val_preds, average="weighted")

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "val_precision": val_precision,
                    "val_recall": val_recall,
                    "val_f1": val_f1,
                },
                step=epoch,
            )

            print(
                f"Epoch {epoch + 1}/{config.training.epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
                f"Val F1: {val_f1:.4f}"
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0

                checkpoint_path = os.path.join(output_dir, "best_model.pth")
                torch.save(classifier.model.state_dict(), checkpoint_path)
                print(f"New best model (val f1: {best_val_f1:.4f})")

                model_path = os.path.join(output_dir, "best_model")
                classifier.save_model(model_path)
            else:
                patience_counter += 1
                if patience_counter >= config.training.early_stopping_patience:
                    print(f"Early stopping triggered after {epoch + 1} epochs")
                    break

        cm_path = plot_confusion_matrix(
            val_labels,
            val_preds,
            label_encoder.classes_,
            os.path.join(output_dir, "confusion_matrix.png"),
        )
        mlflow.log_artifact(cm_path)

        curves_path = plot_training_curves(history, os.path.join(output_dir, "training_curves.png"))
        mlflow.log_artifact(curves_path)

        report = classification_report(val_labels, val_preds, target_names=label_encoder.classes_)
        report_path = os.path.join(output_dir, "classification_report.txt")
        with open(report_path, "w") as f:
            f.write(report)
        mlflow.log_artifact(report_path)
        print("\n" + report)

        mlflow.pytorch.log_model(
            classifier.model,
            "model",
            registered_model_name=config.mlflow.registered_model_name,
        )

        label_map = {str(i): label for i, label in enumerate(label_encoder.classes_)}
        label_map_path = os.path.join(output_dir, "label_map.json")
        with open(label_map_path, "w") as f:
            json.dump(label_map, f)
        mlflow.log_artifact(label_map_path)

        mlflow.log_metric("best_val_f1", best_val_f1)

    print(f"\nTraining completed. Best validation F1: {best_val_f1:.4f}")
    print(f"Model saved to: {output_dir}")
    print(f"MLflow run ID: {mlflow.active_run().info.run_id}")

    return best_val_f1


def main():
    parser = argparse.ArgumentParser(description="Train spam classification model")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    parser.add_argument("--output", type=str, default="outputs", help="Output directory")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Max sequence length")
    parser.add_argument("--data-path", type=str, default=None, help="Path to data file")
    parser.add_argument("--mlflow-uri", type=str, default=None, help="MLflow tracking URI")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.lr:
        config.training.lr = args.lr
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.epochs:
        config.training.epochs = args.epochs
    if args.max_seq_len:
        config.training.max_seq_len = args.max_seq_len
    if args.data_path:
        config.data.data_path = args.data_path
    if args.mlflow_uri:
        config.mlflow.tracking_uri = args.mlflow_uri

    train(config, args.output)


if __name__ == "__main__":
    main()
