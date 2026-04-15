#!/bin/bash

# =============================================================================
# Docker Build Script for Spam Classifier
# =============================================================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
IMAGE_NAME="spam-classifier-bert"
IMAGE_TAG="latest"
REGISTRY="ghcr.io"
USERNAME="${GITHUB_USERNAME:-your-username}"
PUSH=false

# Print usage
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -n, --name       Image name (default: spam-classifier-bert)"
    echo "  -t, --tag        Image tag (default: latest)"
    echo "  -u, --username   GitHub username for registry"
    echo "  -p, --push       Push to registry after build"
    echo "  -h, --help       Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0                                    # Build with defaults"
    echo "  $0 -t v1.0.0                          # Build with specific tag"
    echo "  $0 -u myuser -p                       # Build and push to GHCR"
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -n|--name)
            IMAGE_NAME="$2"
            shift 2
            ;;
        -t|--tag)
            IMAGE_TAG="$2"
            shift 2
            ;;
        -u|--username)
            USERNAME="$2"
            shift 2
            ;;
        -p|--push)
            PUSH=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            usage
            exit 1
            ;;
    esac
done

FULL_IMAGE_NAME="${IMAGE_NAME}:${IMAGE_TAG}"
GHCR_IMAGE="${REGISTRY}/${USERNAME}/${IMAGE_NAME}:${IMAGE_TAG}"

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Building Spam Classifier Docker Image${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "Image Name: ${GREEN}${FULL_IMAGE_NAME}${NC}"
echo -e "Image Tag:  ${GREEN}${IMAGE_TAG}${NC}"
echo ""

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo -e "${RED}Error: Docker is not installed${NC}"
    exit 1
fi

# Check if Dockerfile exists
if [ ! -f "Dockerfile" ]; then
    echo -e "${RED}Error: Dockerfile not found in current directory${NC}"
    exit 1
fi

# Build the image
echo -e "${YELLOW}Building Docker image...${NC}"
docker build \
    --target runtime \
    -t "${FULL_IMAGE_NAME}" \
    -f Dockerfile \
    .

if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}✓ Build successful!${NC}"
    echo ""
    
    # Show image info
    echo -e "${BLUE}Image Information:${NC}"
    docker images "${FULL_IMAGE_NAME}" --format "  Size: {{.Size}}\n  Created: {{.CreatedAt}}"
    echo ""
    
    # Tag for GHCR if pushing
    if [ "$PUSH" = true ]; then
        echo -e "${YELLOW}Tagging for GitHub Container Registry...${NC}"
        docker tag "${FULL_IMAGE_NAME}" "${GHCR_IMAGE}"
        echo -e "${GREEN}✓ Tagged as ${GHCR_IMAGE}${NC}"
        echo ""
        
        # Push to GHCR
        echo -e "${YELLOW}Pushing to GitHub Container Registry...${NC}"
        docker push "${GHCR_IMAGE}"
        
        if [ $? -eq 0 ]; then
            echo ""
            echo -e "${GREEN}✓ Push successful!${NC}"
            echo -e "Image URL: ${BLUE}${GHCR_IMAGE}${NC}"
        else
            echo ""
            echo -e "${RED}✗ Push failed!${NC}"
            echo -e "Make sure you are logged in to GHCR:"
            echo -e "  echo \$CR_PAT | docker login ghcr.io -u USERNAME --password-stdin"
            exit 1
        fi
    fi
    
    echo ""
    echo -e "${BLUE}To run the container:${NC}"
    echo -e "  docker run --rm ${FULL_IMAGE_NAME}"
    echo ""
    echo -e "${BLUE}To run with volume mounts:${NC}"
    echo -e "  docker run --rm -v \$(pwd)/data:/app/data -v \$(pwd)/models:/app/models ${FULL_IMAGE_NAME}"
else
    echo ""
    echo -e "${RED}✗ Build failed!${NC}"
    exit 1
fi
