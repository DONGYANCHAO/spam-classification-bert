#!/bin/bash

# =============================================================================
# Docker Run Script for Spam Classifier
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
CONTAINER_NAME="spam-classifier"
COMMAND="train"
DETACH=false

# Print usage
usage() {
    echo "Usage: $0 [OPTIONS] [COMMAND]"
    echo ""
    echo "Commands:"
    echo "  train       Run training (default)"
    echo "  predict     Run prediction"
    echo "  bash        Start interactive shell"
    echo "  python      Run Python with arguments"
    echo ""
    echo "Options:"
    echo "  -n, --name          Container name (default: spam-classifier)"
    echo "  -i, --image         Image name (default: spam-classifier-bert)"
    echo "  -t, --tag           Image tag (default: latest)"
    echo "  -d, --detach        Run in detached mode"
    echo "  -e, --env           Set environment variable (can be used multiple times)"
    echo "  -h, --help          Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0                                    # Run training"
    echo "  $0 train                              # Run training explicitly"
    echo "  $0 predict                            # Run prediction"
    echo "  $0 bash                               # Start interactive shell"
    echo "  $0 python -m src.predict --help       # Run Python module"
    echo "  $0 -d train                           # Run training in background"
}

# Parse arguments
ENV_VARS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        -n|--name)
            CONTAINER_NAME="$2"
            shift 2
            ;;
        -i|--image)
            IMAGE_NAME="$2"
            shift 2
            ;;
        -t|--tag)
            IMAGE_TAG="$2"
            shift 2
            ;;
        -d|--detach)
            DETACH=true
            shift
            ;;
        -e|--env)
            ENV_VARS+=("-e" "$2")
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        train|predict|bash|python)
            COMMAND="$1"
            shift
            break
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            usage
            exit 1
            ;;
    esac
done

FULL_IMAGE_NAME="${IMAGE_NAME}:${IMAGE_TAG}"

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Running Spam Classifier Container${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "Image:   ${GREEN}${FULL_IMAGE_NAME}${NC}"
echo -e "Command: ${GREEN}${COMMAND}${NC}"
echo ""

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo -e "${RED}Error: Docker is not installed${NC}"
    exit 1
fi

# Check if image exists
if ! docker image inspect "${FULL_IMAGE_NAME}" &> /dev/null; then
    echo -e "${YELLOW}Image not found locally. Building...${NC}"
    ./build.sh -n "${IMAGE_NAME}" -t "${IMAGE_TAG}"
fi

# Create directories if they don't exist
mkdir -p data models outputs logs

# Base docker run command
DOCKER_ARGS=(
    "--rm"
    "--name" "${CONTAINER_NAME}"
    "-v" "$(pwd)/data:/app/data"
    "-v" "$(pwd)/models:/app/models"
    "-v" "$(pwd)/outputs:/app/outputs"
    "-v" "$(pwd)/logs:/app/logs"
    "-e" "PYTHONUNBUFFERED=1"
)

# Add detach flag if specified
if [ "$DETACH" = true ]; then
    DOCKER_ARGS+=("-d")
    echo -e "${YELLOW}Running in detached mode${NC}"
fi

# Add custom environment variables
DOCKER_ARGS+=("${ENV_VARS[@]}")

# Execute based on command
case $COMMAND in
    train)
        echo -e "${YELLOW}Starting training...${NC}"
        docker run "${DOCKER_ARGS[@]}" "${FULL_IMAGE_NAME}" python -m src.train
        ;;
    
    predict)
        echo -e "${YELLOW}Running prediction...${NC}"
        if [ $# -eq 0 ]; then
            # Default prediction with sample text
            docker run "${DOCKER_ARGS[@]}" "${FULL_IMAGE_NAME}" \
                python -m src.predict \
                --model-path /app/models/final_model \
                --text "恭喜您中奖了！请回复领取奖金"
        else
            # Pass remaining arguments to predict
            docker run "${DOCKER_ARGS[@]}" "${FULL_IMAGE_NAME}" \
                python -m src.predict "$@"
        fi
        ;;
    
    bash)
        echo -e "${YELLOW}Starting interactive shell...${NC}"
        docker run -it "${DOCKER_ARGS[@]}" "${FULL_IMAGE_NAME}" /bin/bash
        ;;
    
    python)
        echo -e "${YELLOW}Running Python...${NC}"
        docker run "${DOCKER_ARGS[@]}" "${FULL_IMAGE_NAME}" python "$@"
        ;;
    
    *)
        echo -e "${RED}Unknown command: ${COMMAND}${NC}"
        usage
        exit 1
        ;;
esac

if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}✓ Execution completed successfully!${NC}"
else
    echo ""
    echo -e "${RED}✗ Execution failed!${NC}"
    exit 1
fi
