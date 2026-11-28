#!/usr/bin/env python3
"""
Generate a synthetic top-down traffic video for testing the pipeline.

Renders a road scene with colored "vehicles" driving in both directions,
crossing a vertical center line — ideal for exercising the line-crossing
counter and the dashboard even without a real camera.

Usage:
    python scripts/generate_sample_video.py --out assets/sample_traffic.mp4

Requires: opencv-python, numpy  (pip install opencv-python numpy)
"""

import argparse
import math
import os

import cv2
import numpy as np

W, H = 1280, 720
LANES = [330, 395, 460, 525]  # y-centers of four lanes (two each direction)

# vehicle colors in BGR
VEHICLE_COLORS = [
    (40, 60, 220),    # red-ish
    (230, 120, 40),   # blue-ish
    (40, 200, 230),   # yellow-ish
    (60, 190, 60),    # green
    (230, 230, 230),  # white
    (140, 60, 160),   # purple
]


def make_car(color_bgr, heading_right=True):
    """Return a small RGBA car sprite (body + roof + windshield)."""
    car = np.zeros((64, 128, 4), np.uint8)
    b, g, r = color_bgr
    # body
    cv2.rectangle(car, (4, 14), (124, 54), (b, g, r, 255), -1)
    # cabin/roof
    cv2.rectangle(car, (34, 4), (94, 18), (int(b * 0.7), int(g * 0.7),
                                          int(r * 0.7), 255), -1)
    # windshield hints
    cv2.rectangle(car, (40, 20), (56, 30), (200, 200, 200, 160), -1)
    cv2.rectangle(car, (72, 20), (88, 30), (200, 200, 200, 160), -1)
    # wheels
    cv2.rectangle(car, (14, 50), (30, 62), (20, 20, 20, 255), -1)
    cv2.rectangle(car, (98, 50), (114, 62), (20, 20, 20, 255), -1)
    if not heading_right:
        car = cv2.flip(car, 1)
    return car


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/sample_traffic.mp4")
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.out, fourcc, args.fps, (W, H))

    rng = np.random.default_rng(7)
    cars = []
    sprites = {}
    for i in range(10):
        lane = int(rng.choice(LANES))
        right = lane in (330, 460)          # lanes 330/460 go right
        color = VEHICLE_COLORS[i % len(VEHICLE_COLORS)]
        if color not in sprites:
            sprites[color] = make_car(color, right)
        cars.append({
            "lane": lane, "right": right, "color": color,
            "x": float(rng.uniform(0, W)),
            "speed": float(rng.uniform(90, 190)) * (1 if right else -1),
            "sprite": sprites[color],
        })

    total = args.seconds * args.fps
    for f in range(total):
        t = f / args.fps
        # asphalt background with subtle gradient
        frame = np.full((H, W, 3), (45, 52, 64), np.uint8)
        road = np.zeros((H, W, 3), np.uint8)
        cv2.rectangle(road, (0, 290), (W, 560), (35, 40, 50), -1)
        # edge lines
        cv2.line(road, (0, 300), (W, 300), (180, 180, 180), 3)
        cv2.line(road, (0, 550), (W, 550), (180, 180, 180), 3)
        # dashed lane markings
        for y in (362, 427, 492):
            for x in range(0, W, 80):
                cv2.rectangle(road, (x, y), (x + 40, y + 4),
                              (200, 200, 200), -1)
        frame = cv2.add(frame, road)

        # center counting line (matches COUNT_LINE=0.5,0,0.5,1)
        cv2.line(frame, (W // 2, 280), (W // 2, 570), (0, 0, 255), 4)

        for c in cars:
            c["x"] += c["speed"] / args.fps
            if c["right"] and c["x"] > W + 140:
                c["x"] = -140
            if not c["right"] and c["x"] < -140:
                c["x"] = W + 140
            spr = c["sprite"]
            x = int(c["x"]) - spr.shape[1] // 2
            y = c["lane"] - spr.shape[0] // 2
            x1, y1 = max(x, 0), max(y, 0)
            x2, y2 = min(x + spr.shape[1], W), min(y + spr.shape[0], H)
            if x2 <= x1 or y2 <= y1:
                continue
            roi = frame[y1:y2, x1:x2]
            sp = spr[y1 - y:y2 - y, x1 - x:x2 - x]
            alpha = sp[:, :, 3:4] / 255.0
            frame[y1:y2, x1:x2] = (
                sp[:, :, :3] * alpha + roi * (1 - alpha)
            ).astype(np.uint8)

        # timestamp overlay
        cv2.putText(frame, f"t={t:05.1f}s  SAMPLE TRAFFIC", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        writer.write(frame)
        if f % (args.fps * 10) == 0:
            print(f"frame {f}/{total}")

    writer.release()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
