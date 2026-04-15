import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.config import Config
from src.data.dataset import load_and_prepare_data
from src.model.model import create_model


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def plot_confusion_matrix(y_true: list[int], y_pred: list[int], save_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Spam", "Spam"],
        yticklabels=["Not Spam", "Spam"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    device: str,
) -> tuple[float, list[int], list[int]]:
    model.train()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        loss, logits = model(input_ids, attention_mask, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        preds = model.predict(logits)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / len(dataloader)
    return avg_loss, all_preds, all_labels


def validate(
    model: nn.Module, dataloader: DataLoader, device: str
) -> tuple[float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            loss, logits = model(input_ids, attention_mask, labels)
            total_loss += loss.item()

            preds = model.predict(logits)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(dataloader)
    return avg_loss, all_preds, all_labels


def train(config: Config) -> None:
    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)

    with mlflow.start_run():
        mlflow.log_params(
            {
                "model_name": config.training.model_name,
                "max_seq_len": config.training.max_seq_len,
                "batch_size": config.training.batch_size,
                "epochs": config.training.epochs,
                "lr": config.training.lr,
                "weight_decay": config.training.weight_decay,
                "warmup_steps": config.training.warmup_steps,
                "validation_split": config.training.validation_split,
                "random_seed": config.training.random_seed,
            }
        )

        train_dataset, val_dataset = load_and_prepare_data(
            config.data.data_path, config.training
        )

        train_loader = DataLoader(
            train_dataset, batch_size=config.training.batch_size, shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=config.training.batch_size, shuffle=False
        )

        model = create_model(config.training)
        model = model.to(config.training.device)

        optimizer = AdamW(
            model.parameters(),
            lr=config.training.lr,
            weight_decay=config.training.weight_decay,
        )

        total_steps = len(train_loader) * config.training.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.training.warmup_steps,
            num_training_steps=total_steps,
        )

        best_val_f1 = 0.0
        best_model_state = None

        for epoch in range(config.training.epochs):
            print(f"\nEpoch {epoch + 1}/{config.training.epochs}")

            train_loss, train_preds, train_labels = train_epoch(
                model, train_loader, optimizer, scheduler, config.training.device
            )
            train_metrics = compute_metrics(train_labels, train_preds)

            val_loss, val_preds, val_labels = validate(model, val_loader, config.training.device)
            val_metrics = compute_metrics(val_labels, val_preds)

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Train Accuracy: {train_metrics['accuracy']:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"Val Precision: {val_metrics['precision']:.4f}")
            print(f"Val Recall: {val_metrics['recall']:.4f}")
            print(f"Val F1: {val_metrics['f1']:.4f}")

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_metrics["accuracy"],
                    "val_loss": val_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_precision": val_metrics["precision"],
                    "val_recall": val_metrics["recall"],
                    "val_f1": val_metrics["f1"],
                },
                step=epoch,
            )

            if val_metrics["f1"] > best_val_f1:
                best_val_f1 = val_metrics["f1"]
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        _, val_preds, val_labels = validate(model, val_loader, config.training.device)
        cm_path = "confusion_matrix.png"
        plot_confusion_matrix(val_labels, val_preds, cm_path)
        mlflow.log_artifact(cm_path)

        signature = mlflow.models.infer_signature(
            model_input={
                "input_ids": np.random.randint(0, 30522, (1, config.training.max_seq_len)),
                "attention_mask": np.random.randint(0, 2, (1, config.training.max_seq_len)),
            },
            model_output=np.array([[0.5, 0.5]]),
        )

        mlflow.pytorch.log_model(
            model,
            artifact_path=config.mlflow.artifact_path,
            signature=signature,
            registered_model_name=config.mlflow.registered_model_name,
        )

        print(f"\nTraining completed! Best Val F1: {best_val_f1:.4f}")


if __name__ == "__main__":
    config = Config()
    train(config)
