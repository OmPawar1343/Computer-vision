#!/usr/bin/env python3
"""
CPU fallback vehicle-analytics pipeline.

Mirrors the DeepStream pipeline's stages 1:1 so the whole system can be
demonstrated end-to-end without an NVIDIA GPU:

    RTSP stream ──▶ frame grab (cv2.VideoCapture)
                ──▶ vehicle detection   (YOLOv8n ONNX via cv2.dnn)
                ──▶ multi-object track  (IoU + centroid tracker -> IDs)
                ──▶ color classification (HSV histogram on the crop)
                ──▶ line-cross counter  (same logic as analytics_probe.py)
                ──▶ async Postgres writer (db_writer.DbWriter)
                ──▶ optional annotated preview window (--show)

DeepStream version: deepstream/pipeline.py + probes/analytics_probe.py
This version : cpu_pipeline/pipeline_cpu.py

Usage:
    pip install -r cpu_pipeline/requirements.txt
    python cpu_pipeline/pipeline_cpu.py \
        --source rtsp://localhost:8554/cam \
        --model cpu_pipeline/models/yolov8n.onnx \
        --show

Environment:
    DATABASE_URL, COUNT_LINE, VEHICLE_CLASSES — same as DeepStream path.
"""

import argparse
import os
import queue
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import onnxruntime as ort

from db_writer import DbWriter

# ----------------------------------------------------------------------
# config
# ----------------------------------------------------------------------
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://vehicle:vehicle@localhost:5432/vehicle_analytics",
)

# COCO class ids that are vehicles (YOLOv8 is COCO-pretrained):
#   1=bicycle 2=car 3=motorcycle 5=bus 7=truck
VEHICLE_CLASSES = {
    int(c) for c in os.getenv("VEHICLE_CLASSES", "1,2,3,5,7").split(",")
}
VEHICLE_NAMES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.35"))
NMS_IOU = float(os.getenv("NMS_IOU", "0.45"))
CROSS_DEBOUNCE = int(os.getenv("CROSS_DEBOUNCE_FRAMES", "15"))
SOURCE_NAME = os.getenv("SOURCE_NAME", "")


def parse_line(s):
    x1, y1, x2, y2 = [float(v) for v in s.split(",")]
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


COUNT_LINE = parse_line(os.getenv("COUNT_LINE", "0.5,0,0.5,1"))


# ----------------------------------------------------------------------
# detector — YOLOv8n ONNX through OpenCV DNN
# ----------------------------------------------------------------------
class Detector:
    """YOLOv8 inference: blob -> net -> decode (cx,cy,w,h + class scores)
    -> NMS. Output tensor is (1, 84, 8400): 4 box coords + 80 classes."""

    def __init__(self, model_path, input_size=640):
        # onnxruntime CPU provider — cv2.dnn can't parse YOLOv8's DFL
        # reshape layer, so we run the ONNX directly.
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
        self.session = ort.InferenceSession(
            model_path, sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.size = input_size

    def detect(self, frame):
        h, w = frame.shape[:2]
        resized = cv2.resize(frame, (self.size, self.size))
        blob = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = blob.transpose(2, 0, 1)[None] / 255.0   # NCHW float32
        out = self.session.run(None, {self.input_name: blob})[0]
        out = out[0].T                                    # (8400, 84)

        boxes, confidences, class_ids = [], [], []
        for row in out:
            cls_scores = row[4:]
            cls_id = int(np.argmax(cls_scores))
            score = float(cls_scores[cls_id])
            if cls_id not in VEHICLE_CLASSES or score < CONF_THRESHOLD:
                continue
            # YOLOv8 emits boxes in input-resolution pixels (self.size),
            # not normalized — scale to original frame coords.
            scale = np.array([w, h, w, h], dtype=np.float32) / self.size
            cx, cy, bw, bh = row[:4] * scale
            x1 = max(0.0, cx - bw / 2)
            y1 = max(0.0, cy - bh / 2)
            boxes.append([x1, y1, bw, bh])
            confidences.append(score)
            class_ids.append(cls_id)

        keep = cv2.dnn.NMSBoxes(
            boxes, confidences, CONF_THRESHOLD, NMS_IOU
        ) if boxes else []

        detections = []
        for i in np.array(keep).flatten():
            x, y, bw, bh = boxes[i]
            detections.append({
                "bbox": (int(x), int(y), int(bw), int(bh)),
                "conf": confidences[i],
                "class_id": class_ids[i],
                "class_name": VEHICLE_NAMES.get(class_ids[i], "vehicle"),
            })
        return detections


# ----------------------------------------------------------------------
# tracker — lightweight IoU/centroid tracker (SORT-lite)
# ----------------------------------------------------------------------
class SimpleTracker:
    """Assigns persistent integer IDs to detections.

    Matching: IoU > 0.3 first, then nearest-centroid fallback within a
    gate distance. Unmatched detections spawn new tracks; tracks not seen
    for MAX_AGE frames are dropped. Equivalent role to nvtracker/NvDCF.
    """

    MAX_AGE = 45          # frames a track survives without a detection
    CENTROID_GATE = 120   # px — max centroid jump for a match

    def __init__(self):
        self.tracks = {}       # id -> {"bbox","center","class","age","hits"}
        self.next_id = 1

    @staticmethod
    def _center(bbox):
        x, y, w, h = bbox
        return (x + w / 2.0, y + h / 2.0)

    @staticmethod
    def _iou(a, b):
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b
        ax2, ay2, bx2, by2 = ax1 + aw, ay1 + ah, bx1 + bw, by1 + bh
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = aw * ah + bw * bh - inter
        return inter / union if union else 0.0

    def update(self, detections, frame_wh):
        w, h = frame_wh
        # age all tracks
        for t in self.tracks.values():
            t["age"] += 1

        matched_t, matched_d = set(), set()
        # pass 1: IoU matching
        pairs = []
        for tid, t in self.tracks.items():
            for i, d in enumerate(detections):
                pairs.append((self._iou(t["bbox"], d["bbox"]), tid, i))
        for iou, tid, di in sorted(pairs, reverse=True):
            if iou < 0.3 or tid in matched_t or di in matched_d:
                continue
            self._assign(tid, detections[di])
            matched_t.add(tid)
            matched_d.add(di)

        # pass 2: centroid fallback for the rest
        for di, d in enumerate(detections):
            if di in matched_d:
                continue
            cx, cy = self._center(d["bbox"])
            best, best_d = None, self.CENTROID_GATE
            for tid, t in self.tracks.items():
                if tid in matched_t:
                    continue
                tx, ty = t["center"]
                dist = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
                if dist < best_d:
                    best, best_d = tid, dist
            if best is not None:
                self._assign(best, d)
                matched_t.add(best)
                matched_d.add(di)

        # spawn new tracks for unmatched detections
        for di, d in enumerate(detections):
            if di in matched_d:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {
                "bbox": d["bbox"], "center": self._center(d["bbox"]),
                "class": d["class_name"], "conf": d["conf"],
                "age": 0, "hits": 1, "color": None,
            }

        # drop stale tracks
        for tid in [t for t, v in self.tracks.items()
                    if v["age"] > self.MAX_AGE]:
            del self.tracks[tid]

        # return active detections with track ids
        out = []
        det_ids = {id(d): i for i, d in enumerate(detections)}
        for tid, t in self.tracks.items():
            if t["age"] <= 1:
                out.append({"track_id": tid, "bbox": t["bbox"],
                            "center": t["center"], "class": t["class"],
                            "conf": t["conf"], "color": t.get("color")})
        return out

    def _assign(self, tid, det):
        t = self.tracks[tid]
        t["bbox"] = det["bbox"]
        t["center"] = self._center(det["bbox"])
        t["class"] = det["class_name"]
        t["conf"] = det["conf"]
        t["age"] = 0
        t["hits"] += 1


# ----------------------------------------------------------------------
# color classifier — dominant HSV histogram on the vehicle crop
# ----------------------------------------------------------------------
def classify_color(frame, bbox):
    """Estimate dominant vehicle color from its bounding-box crop.

    Low saturation -> neutral (white/gray/black by value).
    Otherwise -> hue bin mapped to a color name. Cheap, robust, and good
    enough for analytics; the DeepStream version swaps in a real CNN.
    """
    x, y, w, h = bbox
    H, W = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None, 0.0
    crop = frame[y1:y2, x1:x2].astype(np.float32)

    # Gray-world white balance: dim/colored footage (dusk, sodium
    # lights, cheap sensors) casts EVERY object the same hue — without
    # correction all cars read as the cast color (e.g. all "blue").
    # Estimate the scene illuminant from a downscaled frame and scale
    # each channel so its mean matches the gray average.
    small = cv2.resize(frame, (160, 90)).astype(np.float32)
    mean = small.reshape(-1, 3).mean(axis=0)          # B,G,R
    gains = mean.mean() / np.maximum(mean, 1.0)       # B,G,R order
    crop *= gains                                     # crop is BGR too
    crop = np.clip(crop, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    # ignore dark pixels (tires/shadow) and blown-out highlights
    mask = (v > 40) & (v < 245)
    if mask.sum() < 20:
        return "black", 0.5
    mean_s = float(s[mask].mean())
    mean_v = float(v[mask].mean())
    if mean_s < 40:                       # neutral
        if mean_v < 70:
            return "black", 0.6
        if mean_v > 190:
            return "white", 0.6
        return "silver", 0.6

    # Dominant hue: histogram peak over SATURATED pixels only (grayscale
    # body panels / windows can't drag the estimate). OpenCV hue 0-179
    # -> degrees = h*2. 36 bins of 10 degrees, lightly smoothed.
    colored = mask & (s > 60)
    if colored.sum() < 20:
        return "silver", 0.5
    h_deg = (hsv[:, :, 0][colored].astype(np.int32) * 2)
    hist = np.bincount(np.clip(h_deg // 10, 0, 35), minlength=36).astype(float)
    hist = np.convolve(hist, [0.25, 0.5, 0.25], mode="same")
    peak = int(hist.argmax())
    mean_deg = (peak * 10 + 5) % 360
    conf = float(np.clip(hist[peak] / hist.sum() * 3, 0.3, 0.95))
    return _nearest_color(mean_deg), conf


# Prototype hues (degrees) — each color name owns an equal ~60° sector of
# the hue circle, so no color has an unfairly wide "catch basin" (the old
# fixed ranges gave blue/green/purple ~3x the territory of warm colors,
# which made almost every dark car classify as blue).
_COLOR_PROTOS = [
    (0,   "red"),
    (30,  "brown"),     # orange
    (60,  "yellow"),
    (140, "green"),
    (215, "blue"),
    (290, "purple"),
]


def _nearest_color(deg):
    """Map a hue in degrees to the nearest prototype color (circular)."""
    best, best_d = _COLOR_PROTOS[0][1], 360.0
    for proto_deg, name in _COLOR_PROTOS:
        d = abs((deg - proto_deg + 180) % 360 - 180)
        if d < best_d:
            best, best_d = name, d
    return best


# ----------------------------------------------------------------------
# line crossing — identical semantics to analytics_probe.py
# ----------------------------------------------------------------------
def side_of(line, x, y):
    return (line["x2"] - line["x1"]) * (y - line["y1"]) - \
           (line["y2"] - line["y1"]) * (x - line["x1"])


def direction_for(line, prev_xy, cur_xy):
    """Crossing direction. A (mostly) vertical counting line is crossed
    horizontally -> east/west; a horizontal line -> north/south."""
    dx = cur_xy[0] - prev_xy[0]
    dy = cur_xy[1] - prev_xy[1]
    lx, ly = line["x2"] - line["x1"], line["y2"] - line["y1"]
    if abs(ly) >= abs(lx):      # vertical line -> horizontal crossing
        return "east" if dx > 0 else "west"
    return "south" if dy > 0 else "north"


# ----------------------------------------------------------------------
# main loop
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.getenv("RTSP_URL",
                                                  "rtsp://localhost:8554/cam"))
    ap.add_argument("--model",
                    default=os.path.join(os.path.dirname(__file__),
                                         "models", "yolov8n.onnx"))
    ap.add_argument("--input-size", type=int, default=416,
                    help="detector input resolution (smaller = faster on CPU)")
    ap.add_argument("--skip", type=int, default=1,
                    help="run detection every N frames (CPU throughput)")
    ap.add_argument("--show", action="store_true",
                    help="open an annotated preview window")
    ap.add_argument("--headless-write", action="store_true",
                    help="skip display even if --show given")
    args = ap.parse_args()

    print(f"[cpu-pipeline] source={args.source}")
    print(f"[cpu-pipeline] model={args.model}")
    print(f"[cpu-pipeline] count_line={COUNT_LINE}")

    detector = Detector(args.model, input_size=args.input_size)
    tracker = SimpleTracker()
    events = queue.Queue(maxsize=1000)
    writer = DbWriter(events, DATABASE_URL)
    writer.start()

    # normalized -> pixel helpers
    cap = cv2.VideoCapture(args.source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        # retry with TCP transport hint for flaky RTSP
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)
        print("[cpu-pipeline] failed to open source")
        raise SystemExit(1)

    # Pace FILE sources to their native fps. cv2 reads an MP4 as fast as
    # the CPU allows; on EOF we reconnect and recount the whole video in
    # a tight loop (thousands of phantom crossings). RTSP is already
    # real-time, so it is left unpaced.
    is_stream = args.source.startswith(("rtsp://", "rtmp://"))
    fps = 0.0 if is_stream else (cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_time = 1.0 / fps if fps > 0 else 0.0
    print(f"[cpu-pipeline] fps={fps:.1f} paced={'no' if is_stream else 'yes'}")

    # track-side state for crossing detection
    track_state = {}   # tid -> {"side","xy","last_cross","color","conf"}
    frame_idx = 0
    show = args.show and not args.headless_write

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[cpu-pipeline] stream ended — reconnecting in 2s")
                time.sleep(2)
                cap.release()
                cap = cv2.VideoCapture(args.source, cv2.CAP_FFMPEG)
                # file loops restart from frame 0 — reset tracker state so
                # IDs are fresh and no stale track can phantom-cross
                tracker = SimpleTracker()
                track_state.clear()
                continue

            fh, fw = frame.shape[:2]
            # CPU-friendly frame skipping: detection runs every --skip
            # frames; on skipped frames we reuse the last tracks so the
            # crossing logic still sees motion between processed frames.
            tick = time.monotonic()
            if frame_idx % args.skip == 0:
                detections = detector.detect(frame)
                tracks = tracker.update(detections, (fw, fh))
            else:
                tracks = [
                    {"track_id": tid, "bbox": t["bbox"],
                     "center": t["center"], "class": t["class"],
                     "conf": t["conf"], "color": t.get("color")}
                    for tid, t in tracker.tracks.items() if t["age"] <= 1
                ]

            for tr in tracks:
                tid = tr["track_id"]
                cx = tr["center"][0] / fw
                cy = tr["center"][1] / fh
                side = side_of(COUNT_LINE, cx, cy)
                side_sign = 1 if side > 0 else (-1 if side < 0 else 0)

                # classify color once per track, refresh occasionally
                if tr.get("color") is None or frame_idx % 30 == 0:
                    color, cconf = classify_color(frame, tr["bbox"])
                    if color:
                        tracker.tracks[tid]["color"] = color
                        tr["color"] = color

                st = track_state.setdefault(tid, {
                    "side": side_sign, "xy": (cx, cy),
                    "last_cross": -10**9, "color": tr.get("color"),
                    "conf": tr["conf"],
                })

                if (st["side"] != 0 and side_sign != 0
                        and side_sign != st["side"]
                        and frame_idx - st["last_cross"] > CROSS_DEBOUNCE):
                    event = {
                        "track_id": tid,
                        "color": st.get("color") or tr.get("color"),
                        "direction": direction_for(
                            COUNT_LINE, st["xy"], (cx, cy)),
                        "confidence": tr["conf"],
                        "source": SOURCE_NAME,
                        "crossed_at": datetime.now(timezone.utc),
                    }
                    try:
                        events.put_nowait(event)
                    except queue.Full:
                        print("[cpu-pipeline] event queue full")
                    st["last_cross"] = frame_idx
                    print(f"[count] track={tid} {event['direction']} "
                          f"color={event['color']} "
                          f"class={tr['class']} conf={tr['conf']:.2f}")

                st["side"] = side_sign or st["side"]
                st["xy"] = (cx, cy)
                if tr.get("color"):
                    st["color"] = tr["color"]

                # housekeeping: drop state for dead tracks
                if tid not in tracker.tracks:
                    track_state.pop(tid, None)

            if show:
                _draw(frame, tracks, COUNT_LINE, fw, fh)
                cv2.imshow("vehicle-analytics (cpu)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if frame_idx % 50 == 0:
                print(f"[cpu-pipeline] frame={frame_idx} "
                      f"detections={len(tracks)} "
                      f"tracks={len(tracker.tracks)}")

            # sleep out the remainder of this frame's slot
            if frame_time:
                dt = time.monotonic() - tick
                if dt < frame_time:
                    time.sleep(frame_time - dt)

            frame_idx += 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
        writer.shutdown()


def _draw(frame, tracks, line, fw, fh):
    """Overlay boxes, track IDs and the counting line for --show."""
    x1 = int(line["x1"] * fw); y1 = int(line["y1"] * fh)
    x2 = int(line["x2"] * fw); y2 = int(line["y2"] * fh)
    cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
    for tr in tracks:
        x, y, w, h = tr["bbox"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = f"#{tr['track_id']} {tr['class']} {tr.get('color') or ''}"
        cv2.putText(frame, label, (x, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


if __name__ == "__main__":
    main()
