#!/usr/bin/env bash
# =====================================================================
# Start the DeepStream pipeline inside the official DeepStream SDK
# container (Linux host with NVIDIA GPU + drivers required).
#
# Prerequisites:
#   - nvidia-container-toolkit installed
#   - docker run --gpus all works
#   - models + configs present under ./deepstream
#
# Usage:
#   ./scripts/run_deepstream.sh [extra pipeline.py args]
# =====================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${DEEPSTREAM_IMAGE:-nvcr.io/nvidia/deepstream:7.0-triton-multiarch}"
RTSP="${RTSP_URL:-rtsp://host.docker.internal:8554/cam}"
# On Linux use --network host or replace host.docker.internal with the
# MediaMTX container IP / localhost.

docker run --rm --gpus all \
  --network host \
  -e DISPLAY="${DISPLAY:-}" \
  -e DATABASE_URL="${DATABASE_URL:-postgresql://vehicle:vehicle@localhost:5432/vehicle_analytics}" \
  -e COUNT_LINE="${COUNT_LINE:-0.5,0,0.5,1}" \
  -v "$ROOT/deepstream:/workspace/deepstream" \
  -w /workspace/deepstream \
  "$IMAGE" \
  python3 pipeline.py --rtsp "$RTSP" --config /workspace/deepstream/config "$@"
