#!/usr/bin/env python3
"""One-off diagnostic: scan a video and report where vehicle detections
appear (normalized coords) so a good COUNT_LINE can be chosen.

Usage (inside backend container):
    python scan_positions.py /videos/person-bicycle-car.mp4
"""
import sys
sys.path.insert(0, "/cpu_pipeline")
import cv2
import numpy as np
from pipeline_cpu import Detector, VEHICLE_CLASSES, CONF_THRESHOLD

path = sys.argv[1]
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 5
cap = cv2.VideoCapture(path)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
det = Detector("/cpu_pipeline/models/yolov8n.onnx", input_size=640)

xs, ys = [], []
frames_with = 0
n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    n += 1
    if n % skip:
        continue
    h, w = frame.shape[:2]
    ds = det.detect(frame)
    if ds:
        frames_with += 1
    for d in ds:
        x, y, bw, bh = d["bbox"]
        xs.append((x + bw / 2) / w)
        ys.append((y + bh / 2) / h)
    # pace roughly to fps/skip so long videos don't take forever
cap.release()

xs, ys = np.array(xs), np.array(ys)
print(f"video={path} frames={n} sampled_with_vehicles={frames_with}")
if len(xs):
    print(f"detections={len(xs)}")
    print(f"cx range: {xs.min():.2f}..{xs.max():.2f}  mean={xs.mean():.2f}")
    print(f"cy range: {ys.min():.2f}..{ys.max():.2f}  mean={ys.mean():.2f}")
    hist, edges = np.histogram(xs, bins=10, range=(0, 1))
    print("cx histogram (0->1):", " ".join(f"{int(h)}" for h in hist))
    print("edges:", " ".join(f"{e:.1f}" for e in edges))
