#!/bin/bash
# Big Data ML Pipeline - Run Script
# Authors: Gheorghe Eduard Patru & Cristian Mihoc

set -e

echo "=============================================="
echo "  Big Data ML Pipeline"
echo "  EO Indices + Spark + Dask"
echo "=============================================="
echo ""

# Default number of samples
SAMPLES=${1:-10000}

echo "Running pipeline with $SAMPLES samples..."
echo ""

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "ERROR: Docker is not running. Please start Docker Desktop first."
    exit 1
fi

# Build and run
docker-compose build
docker-compose run --rm bda-pipeline python main.py -n "$SAMPLES"

echo ""
echo "=============================================="
echo "  Pipeline Complete!"
echo "  Results saved to: ./outputs/"
echo "=============================================="
