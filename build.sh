#!/bin/bash

set -e

IMAGE_NAME="spam-classifier"
IMAGE_TAG="${1:-latest}"
FULL_IMAGE_NAME="${IMAGE_NAME}:${IMAGE_TAG}"

echo "Building Docker image: ${FULL_IMAGE_NAME}"

docker build \
    --build-arg BUILDKIT_INLINE_CACHE=1 \
    -t "${FULL_IMAGE_NAME}" \
    -f Dockerfile \
    .

echo "Build completed successfully!"
echo "Image: ${FULL_IMAGE_NAME}"
docker images "${IMAGE_NAME}"
