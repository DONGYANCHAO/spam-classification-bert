# Spam Email Classification with BERT Fine-Tuning

[![CI/CD Pipeline](https://github.com/yourusername/spam-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/spam-classifier/actions/workflows/ci.yml)
[![Python 3.9](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/downloads/release/3-9-0/)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/3-10-0/)
[![Docker](https://img.shields.io/badge/docker-ready-brightgreen.svg)](https://www.docker.com/)
[![MLflow](https://img.shields.io/badge/mlflow-2.9+-orange.svg)](https://mlflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Fine-tuning `bert-base-uncased` for binary spam email classification using PyTorch and HuggingFace Transformers, with complete MLOps engineering implementation.

## Features

- **BERT Fine-tuning**: End-to-end training with `bert-base-uncased`
- **Docker Containerization**: Multi-stage build for minimal image size
- **CI/CD Pipeline**: GitHub Actions with linting, testing, and Docker build
- **MLflow Integration**: Experiment tracking, model registry, and version management
- **CPU Inference Support**: Optimized for CPU deployment

## Project Structure

```
spam-classifier/
├── .github/
│   └── workflows/
│       └── ci.yml              # CI/CD pipeline
├── config/
│   └── default.yaml            # Training configuration
├── data/                       # Dataset directory
├── outputs/                    # Model outputs
├── scripts/
│   └── model_management.py     # MLflow model management
├── src/
│   ├── __init__.py
│   ├── config.py               # Configuration management
│   ├── dataset.py              # Dataset and DataLoader
│   ├── inference.py            # Inference script
│   ├── model.py                # Model definition
│   └── train.py                # Training script with MLflow
├── tests/
│   ├── __init__.py
│   └── test_spam.py            # Unit tests
├── .dockerignore
├── docker-compose.yml
├── Dockerfile
├── mlflow_server.yml           # MLflow server config
├── pyproject.toml
├── requirements.txt
├── build.sh
└── run.sh
```

## Quick Start

### 1. Prepare Data

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/tapakah68/email-spam-classification/data) and place `email_spam.csv` in the `data/` directory.

### 2. Local Training

```bash
# Install dependencies
pip install -r requirements.txt

# Run training
python -m src.train --config config/default.yaml

# Or with custom parameters
python -m src.train \
    --lr 2e-5 \
    --batch-size 16 \
    --epochs 5 \
    --data-path data/email_spam.csv
```

### 3. Docker Deployment

```bash
# Build image
./build.sh

# Run container
./run.sh

# Or use docker-compose
docker-compose up -d
```

### 4. Inference

```bash
# Single text prediction
python -m src.inference \
    --model-path outputs/best_model \
    --text "This is a test email"

# Batch prediction from file
python -m src.inference \
    --model-path outputs/best_model \
    --input-file input.txt \
    --output-file predictions.txt
```

## MLflow Integration

### Start MLflow Server

```bash
# Using docker-compose
docker-compose -f mlflow_server.yml up -d

# Or directly with MLflow
mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --default-artifact-root ./mlruns \
    --host 0.0.0.0 \
    --port 5000
```

### Model Management

```bash
# List registered models
python scripts/model_management.py --tracking-uri http://localhost:5000 list-models

# Compare runs
python scripts/model_management.py --tracking-uri http://localhost:5000 compare

# Promote model to production
python scripts/model_management.py --tracking-uri http://localhost:5000 promote \
    --model-name spam_bert_classifier \
    --version 1 \
    --stage Production

# Export model
python scripts/model_management.py --tracking-uri http://localhost:5000 export \
    --model-name spam_bert_classifier \
    --version 1 \
    --output exported_model
```

### MLflow Features

- **Hyperparameter Tracking**: lr, batch_size, epochs, max_seq_len
- **Metrics Logging**: loss, accuracy, precision, recall, f1
- **Artifacts**: Model checkpoint, confusion matrix, training curves
- **Model Registry**: Automatic registration of best model

## Configuration

Edit `config/default.yaml` or create custom config:

```yaml
training:
  lr: 2.0e-05
  batch_size: 16
  epochs: 5
  max_seq_len: 128
  model_name: bert-base-uncased

mlflow:
  tracking_uri: http://localhost:5000
  experiment_name: spam_classification
  registered_model_name: spam_bert_classifier

data:
  data_path: data/email_spam.csv
```

## CI/CD Pipeline

The GitHub Actions workflow includes:

1. **Code Quality**: black, isort, flake8, pylint, mypy
2. **Testing**: pytest with coverage (Python 3.9/3.10)
3. **Docker Build**: Multi-stage build with caching
4. **Security Scan**: Trivy vulnerability scanner
5. **Model Training**: Optional training trigger

### Workflow Badge

```markdown
[![CI/CD Pipeline](https://github.com/yourusername/spam-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/spam-classifier/actions/workflows/ci.yml)
```

## Development

### Setup Development Environment

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or
.\.venv\Scripts\activate  # Windows

# Install dev dependencies
pip install -e ".[dev]"
```

### Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html
```

### Code Formatting

```bash
# Format code
black src/ tests/
isort src/ tests/

# Check formatting
black --check src/ tests/
isort --check-only src/ tests/
```

## Model Performance

| Metric | Not Spam | Spam |
|--------|----------|------|
| Precision | 0.80 | 1.00 |
| Recall | 1.00 | 0.40 |
| F1 | 0.89 | 0.57 |
| **Overall Accuracy** | | **0.82** |

> Note: Performance can be improved with a larger, more balanced dataset.

## Docker Commands

```bash
# Build with specific tag
./build.sh v1.0.0

# Run with custom paths
./run.sh latest /path/to/data /path/to/outputs

# Manual Docker commands
docker build -t spam-classifier:latest .
docker run --rm -v ./data:/app/data -v ./outputs:/app/outputs spam-classifier:latest
```

## API Reference

### SpamClassifier

```python
from src.model import SpamClassifier

classifier = SpamClassifier(
    model_name="bert-base-uncased",
    num_labels=2,
    device="cpu"
)
classifier.load_model()

result = classifier.predict("Your email text here")
# Returns: {"predicted_class": 0, "predicted_label": "not_spam", "probabilities": {...}}
```

### Training

```python
from src.train import train
from src.config import Config

config = Config()
config.training.epochs = 10
train(config, output_dir="outputs")
```

## License

MIT License

## Acknowledgments

- [HuggingFace Transformers](https://huggingface.co/transformers/)
- [MLflow](https://mlflow.org/)
- [Kaggle Dataset](https://www.kaggle.com/datasets/tapakah68/email-spam-classification)
