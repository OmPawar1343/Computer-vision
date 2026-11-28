#!/usr/bin/env bash
# =====================================================================
# Publish a video file as a looping RTSP stream to MediaMTX.
#
# Usage:
#   ./scripts/push_video.sh /path/to/traffic.mp4 [stream-name]
#
# Default stream name: "cam"  ->  rtsp://localhost:8554/cam
# Requires: ffmpeg  (winget install ffmpeg / apt install ffmpeg)
# =====================================================================
set -euo pipefail

INPUT="${1:?usage: push_video.sh <video-file> [stream-name]}"
STREAM="${2:-cam}"
RTSP="rtsp://localhost:8554/${STREAM}"

if [ ! -f "$INPUT" ]; then
  echo "file not found: $INPUT"
  exit 1
fi

echo "Publishing $INPUT -> $RTSP (looping)"
echo "Verify in VLC: Media -> Open Network Stream -> $RTSP"

exec ffmpeg -re -stream_loop -1 -i "$INPUT" \
  -c:v libx264 -preset veryfast -tune zerolatency \
  -pix_fmt yuv420p -g 30 -b:v 2M \
  -an \
  -f rtsp -rtsp_transport tcp "$RTSP"
