#!/bin/bash

set -e

IMAGE_NAME="spam-classifier"
IMAGE_TAG="${1:-latest}"
FULL_IMAGE_NAME="${IMAGE_NAME}:${IMAGE_TAG}"

DATA_PATH="${2:-./data}"
OUTPUT_PATH="${3:-./outputs}"
CONFIG_PATH="${4:-config/default.yaml}"

echo "Running container from image: ${FULL_IMAGE_NAME}"

docker run --rm \
    -v "${DATA_PATH}:/app/data" \
    -v "${OUTPUT_PATH}:/app/outputs" \
    -e MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://host.docker.internal:5000}" \
    "${FULL_IMAGE_NAME}" \
    --config "/app/${CONFIG_PATH}"

echo "Container execution completed!"
