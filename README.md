# Spam Email Classification with BERT Fine-Tuning

Fine-tuning `bert-base-uncased` for binary spam email classification using PyTorch and HuggingFace Transformers.

## Overview

This project fine-tunes a pre-trained BERT model to classify emails as spam or not spam. Rather than using a shallow classifier on top of frozen embeddings, the entire model is fine-tuned end-to-end to adapt BERT's representations to the classification task.

## Model & Approach

- **Model:** `bert-base-uncased` via HuggingFace Transformers
- **Task:** Binary sequence classification (spam / not spam)
- **Input:** Email subject and body concatenated into a single text field, tokenized to max 128 tokens
- **Optimizer:** AdamW (`lr=2e-5`), standard for BERT fine-tuning
- **Training:** 5 epochs with a full validation loop; best checkpoint saved by validation accuracy

## Results

| Metric | Not Spam | Spam |
|---|---|---|
| Precision | 0.80 | 1.00 |
| Recall | 1.00 | 0.40 |
| F1 | 0.89 | 0.57 |
| **Overall Accuracy** | | **0.82** |

> **Note:** The validation set is small (17 samples), which limits the reliability of these metrics. Spam recall in particular (0.40) suggests the model needs more training data to generalize well to the minority class. A larger, more balanced dataset would be the primary next step.

## Project Structure
```
├── spam-email-bert-classification.ipynb   # Main notebook
├── requirements.txt                        # Dependencies
└── README.md
```

## Requirements

Python 3.10
```bash
pip install -r requirements.txt
```

## Usage

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/tapakah68/email-spam-classification/data) and place `email_spam.csv` in the project root
2. Run all cells in `spam-email-bert-classification.ipynb`
3. The best model checkpoint is saved as `best_spam_bert.pth`

## Potential Improvements

- Train on a larger, more balanced dataset to improve spam recall
- Add a learning rate scheduler (linear warmup + decay)
- Experiment with longer max token lengths to capture more email context
- Try `bert-large` or a domain-specific model like `roberta-base`
