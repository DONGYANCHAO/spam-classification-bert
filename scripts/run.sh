#!/bin/bash
set -e

IMAGE_NAME="spam-bert-classifier"
IMAGE_TAG=${1:-latest}
COMMAND=${2:-train}

echo "Starting MLflow server..."
docker compose up -d mlflow

sleep 5

case $COMMAND in
    "train")
        echo "Starting training..."
        docker compose run --rm spam-bert-train
        ;;
    "infer")
        echo "Starting inference..."
        docker compose run --rm spam-bert-infer
        ;;
    "shell")
        echo "Starting interactive shell..."
        docker run --rm -it --entrypoint bash ${IMAGE_NAME}:${IMAGE_TAG}
        ;;
    *)
        echo "Unknown command: $COMMAND"
        echo "Available commands: train, infer, shell"
        exit 1
        ;;
esac
