#!/usr/bin/env python3
"""Debug: dump vehicle crops + classified colors to /cpu_pipeline/crops/
so the classifier output can be visually verified."""
import os
import sys
sys.path.insert(0, "/cpu_pipeline")
import cv2
import numpy as np
from pipeline_cpu import Detector, classify_color

OUT = "/cpu_pipeline/crops"
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(OUT):
    os.remove(os.path.join(OUT, f))

path = sys.argv[1] if len(sys.argv) > 1 else "/videos/traffic-flow.mp4"
cap = cv2.VideoCapture(path)
det = Detector("/cpu_pipeline/models/yolov8n.onnx", 640)

seen = 0
n = 0
while seen < 24:
    ok, frame = cap.read()
    if not ok:
        break
    n += 1
    if n % 15:
        continue
    for d in det.detect(frame):
        x, y, w, h = d["bbox"]
        if w < 30 or h < 20:
            continue
        crop = frame[max(0,y):y+h, max(0,x):x+w]
        col, conf = classify_color(frame, d["bbox"])
        hsv = cv2.cvtColor(cv2.resize(crop,(64,64)), cv2.COLOR_BGR2HSV)
        m = (hsv[:,:,2] > 40) & (hsv[:,:,2] < 245) & (hsv[:,:,1] > 60)
        hue = float(np.median(hsv[:,:,0][m])) * 2 if m.sum() > 10 else -1
        fn = f"{OUT}/{seen:02d}_{col}_h{hue:.0f}.jpg"
        cv2.imwrite(fn, cv2.resize(crop, (160, 100)))
        print(f"{fn} conf={conf:.2f} med_hue_deg={hue:.0f}")
        seen += 1
        if seen >= 24:
            break
cap.release()
print("done", seen)
