#!/bin/bash
set -e

echo "Building Docker image for spam-bert-classifier..."

IMAGE_NAME="spam-bert-classifier"
IMAGE_TAG=${1:-latest}

docker build -t ${IMAGE_NAME}:${IMAGE_TAG} .

echo "Build completed successfully!"
echo "Image: ${IMAGE_NAME}:${IMAGE_TAG}"
