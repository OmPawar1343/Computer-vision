"""
AnalyticsProbe — DeepStream pad probe attached after the secondary nvinfer.

Responsibilities
----------------
1. Read NvDsObjectMeta for every detected object in every frame.
2. Keep per-track state (last bounding-box center) keyed by the
   NvDCF tracker-assigned ``object_id`` — this is what guarantees the
   same physical vehicle is counted only once.
3. Detect line crossings: when an object's center moves from one side
   of COUNT_LINE to the other between consecutive frames, emit a
   crossing event (with direction + latest color classification).
4. Persist events asynchronously: events are pushed onto a thread-safe
   queue consumed by a background psycopg worker, so the GStreamer
   streaming thread never blocks on the database.

Notes on DeepStream versions
----------------------------
* Object metadata  : pyds.NvDsObjectMeta (via buffer.get_nvds_batch_meta())
* Tracker ID        : obj_meta.object_id  (set by nvtracker)
* Classification    : nvds_classifier_meta list attached to obj_meta by
                      the secondary nvinfer (infer-on-gie-id).
                      result_label / result_class_id give the color class.
"""

import os
import queue
import threading
import time
from datetime import datetime, timezone

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

try:
    import pyds  # provided by DeepStream SDK
except ImportError:  # allows the module to be linted outside the DS container
    pyds = None

try:
    import psycopg
except ImportError:
    psycopg = None

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://vehicle:vehicle@localhost:5432/vehicle_analytics",
)
COUNT_INTERVAL_SEC = float(os.getenv("COUNT_DEBOUNCE_SEC", "5"))
# Minimum frames between crossings for the same track (anti-flicker).
CROSS_DEBOUNCE_FRAMES = int(os.getenv("CROSS_DEBOUNCE_FRAMES", "10"))

# Vehicle class ids we count on. TrafficCamNet labels:
#   0=background, 1=person, 2=bicycle, 3=car, 4=motorcycle, 5=bus, 6=truck
# YOLO variants differ — adjust via env if you swap the detector.
VEHICLE_CLASS_IDS = {
    int(c) for c in os.getenv("VEHICLE_CLASS_IDS", "3,4,5,6").split(",")
}
VEHICLE_CLASS_NAMES = {3: "car", 4: "motorcycle", 5: "bus", 6: "truck"}

# Line: normalized frame coords (0..1). Default vertical center line.
# Direction is derived from sign of cross product of movement vs line.


def _segment_side(line, x, y):
    """Return signed side of point (x,y) relative to the line segment.
    Positive / negative -> which side; 0 -> on the line."""
    x1, y1, x2, y2 = line["x1"], line["y1"], line["x2"], line["y2"]
    # cross product of line direction and point offset
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


def _direction_for(line, prev_side, cur_side, prev_xy, cur_xy):
    """Decide crossing direction ('north'/'south'/'east'/'west').

    Uses dominant axis of motion relative to the line orientation.
    """
    dx = cur_xy[0] - prev_xy[0]
    dy = cur_xy[1] - prev_xy[1]
    # Line direction vector
    lx, ly = line["x2"] - line["x1"], line["y2"] - line["y1"]
    # A (mostly) vertical counting line is crossed horizontally =>
    # east/west; a horizontal line => north/south.
    if abs(ly) >= abs(lx):
        return "east" if dx > 0 else "west"
    return "south" if dy > 0 else "north"


class DbWriter(threading.Thread):
    """Background worker: drains the event queue and inserts rows.

    Uses a single persistent psycopg connection. If psycopg is not
    installed (e.g. running outside the pipeline container) events are
    logged to stdout instead — handy for local debugging.
    """

    def __init__(self, event_queue, dsn=DATABASE_URL):
        super().__init__(daemon=True, name="db-writer")
        self.q = event_queue
        self.dsn = dsn
        self._conn = None
        self._stop = threading.Event()

    def _connect(self):
        if psycopg is None:
            return False
        try:
            self._conn = psycopg.connect(self.dsn, autocommit=True)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"[db] connect failed: {e}")
            return False

    def run(self):
        connected = self._connect()
        while not self._stop.is_set():
            try:
                event = self.q.get(timeout=0.5)
            except queue.Empty:
                if not connected:  # retry connection periodically
                    connected = self._connect()
                continue

            if psycopg is None or self._conn is None:
                print(f"[event] {event}")
                continue

            try:
                with self._conn.cursor() as cur:
                    # upsert vehicle row, then insert crossing event
                    cur.execute(
                        """
                        INSERT INTO vehicles (track_id, color, first_seen, last_seen)
                        VALUES (%s, %s, now(), now())
                        ON CONFLICT (track_id)
                        DO UPDATE SET color = EXCLUDED.color,
                                      last_seen = now()
                        """,
                        (event["track_id"], event.get("color")),
                    )
                    cur.execute(
                        """
                        INSERT INTO crossing_events
                            (vehicle_id, color, direction, confidence, source, crossed_at)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            event["track_id"],
                            event.get("color"),
                            event["direction"],
                            event.get("confidence"),
                            event.get("source"),
                            event["crossed_at"],
                        ),
                    )
                print(
                    f"[db] crossing: track={event['track_id']} "
                    f"color={event.get('color')} dir={event['direction']}"
                )
            except Exception as e:  # noqa: BLE001
                print(f"[db] insert failed: {e}")
                try:
                    self._conn.close()
                except Exception:  # noqa: BLE001
                    pass
                self._connect()

    def shutdown(self):
        self._stop.set()


class AnalyticsProbe:
    """Pad probe implementing counting + persistence."""

    def __init__(self, count_line):
        self.count_line = count_line
        # track_id -> {"side": ±1, "xy": (cx, cy), "last_cross_frame": n,
        #              "color": str, "conf": float, "class_id": int}
        self.tracks = {}
        self.frame_num = 0
        self.events = queue.Queue(maxsize=1000)
        self.db = DbWriter(self.events)
        self.db.start()
        print(f"[probe] counting line: {count_line}")

    # ------------------------------------------------------------------
    # metadata helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _obj_center(obj_meta, frame_w, frame_h):
        r = obj_meta.rect_params
        cx = (r.left + r.width / 2.0) / frame_w
        cy = (r.top + r.height / 2.0) / frame_h
        return cx, cy

    @staticmethod
    def _latest_color(obj_meta):
        """Pull the color label written by the secondary nvinfer.

        Secondary inference results arrive as NvDsClassifierMeta entries
        in obj_meta.classifier_meta. We take the highest-confidence class.
        Returns (label, confidence) or (None, None).
        """
        if pyds is None:
            return None, None
        best_label, best_conf = None, -1.0
        try:
            l_class = obj_meta.classifier_meta
            while l_class is not None:
                meta = pyds.NvDsClassifierMeta.cast(l_class.data)
                if meta:
                    res = meta.classifier_label  # may be list or single
                    # pyds exposes classifier_label as a list of
                    # NvDsClassifierLabelInfo
                    labels = res if isinstance(res, list) else [res]
                    for lab in labels:
                        conf = float(getattr(lab, "prob", 0.0) or 0.0)
                        if conf > best_conf:
                            best_conf = conf
                            best_label = getattr(lab, "result_label", None)
                l_class = l_class.next
        except Exception as e:  # noqa: BLE001
            print(f"[probe] classifier-meta read failed: {e}")
        return best_label, (best_conf if best_conf >= 0 else None)

    # ------------------------------------------------------------------
    # main probe callback (runs on streaming thread — keep it fast)
    # ------------------------------------------------------------------
    def gst_probe_callback(self, pad, info, _user):
        if pyds is None:
            return Gst.PadProbeReturn.OK

        gst_buffer = info.get_buffer()
        if gst_buffer is None:
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
        if batch_meta is None:
            return Gst.PadProbeReturn.OK

        l_frame = batch_meta.frame_meta_list
        while l_frame is not None:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            frame_w = frame_meta.source_frame_width or 1920
            frame_h = frame_meta.source_frame_height or 1080

            l_obj = frame_meta.obj_meta_list
            while l_obj is not None:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
                l_obj = l_obj.next

                if obj_meta.object_class_id not in VEHICLE_CLASS_IDS:
                    continue
                if obj_meta.tracker_bbox_info.org_bbox_coords is None:
                    continue

                tid = int(obj_meta.object_id)
                cx, cy = self._obj_center(obj_meta, frame_w, frame_h)
                side = _segment_side(self.count_line, cx, cy)
                # Normalise to ±1 (ignore exact-zero noise)
                side_sign = 1 if side > 0 else (-1 if side < 0 else 0)

                prev = self.tracks.get(tid)
                color, color_conf = self._latest_color(obj_meta)

                if prev is None:
                    self.tracks[tid] = {
                        "side": side_sign,
                        "xy": (cx, cy),
                        "last_cross_frame": -10**9,
                        "color": color or VEHICLE_CLASS_NAMES.get(
                            obj_meta.object_class_id, "vehicle"
                        ),
                        "conf": color_conf or obj_meta.confidence,
                    }
                    l_frame_next = l_frame.next
                    continue

                # Crossing test: sign flip across the line
                if (
                    prev["side"] != 0
                    and side_sign != 0
                    and side_sign != prev["side"]
                    and self.frame_num - prev["last_cross_frame"]
                    > CROSS_DEBOUNCE_FRAMES
                ):
                    direction = _direction_for(
                        self.count_line, prev["side"], side_sign,
                        prev["xy"], (cx, cy),
                    )
                    event = {
                        "track_id": tid,
                        "color": color or prev["color"],
                        "direction": direction,
                        "confidence": color_conf or prev["conf"],
                        "source": os.getenv("SOURCE_NAME", ""),
                        "crossed_at": datetime.now(timezone.utc),
                    }
                    try:
                        self.events.put_nowait(event)
                    except queue.Full:
                        print("[probe] event queue full — dropping event")
                    prev["last_cross_frame"] = self.frame_num
                    print(
                        f"[count] track={tid} {event['direction']} "
                        f"color={event['color']} @ {event['crossed_at']}"
                    )

                prev["side"] = side_sign or prev["side"]
                prev["xy"] = (cx, cy)
                if color:
                    prev["color"] = color
                if color_conf:
                    prev["conf"] = color_conf

            l_frame = l_frame.next

        self.frame_num += 1

        # Garbage-collect stale tracks occasionally (bounded memory)
        if self.frame_num % 300 == 0:
            stale = [
                t for t, s in self.tracks.items()
                if self.frame_num - s["last_cross_frame"] > 3000
                and s["side"] == 0
            ]
            # keep it simple: only prune tracks not seen recently is hard
            # without liveness info; cap dict size defensively
            if len(self.tracks) > 5000:
                for t in list(self.tracks)[:1000]:
                    self.tracks.pop(t, None)

        return Gst.PadProbeReturn.OK

    def shutdown(self):
        self.db.shutdown()
