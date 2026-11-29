"""
Async PostgreSQL writer for the CPU fallback pipeline.

Same contract as the DeepStream probe's DbWriter: events are pushed onto
a bounded queue and inserted by a background thread so the video loop
never blocks on the database. If psycopg/Postgres is unreachable, events
are printed to stdout instead.
"""

import os
import queue
import threading
from datetime import datetime, timezone

try:
    import psycopg
except ImportError:
    psycopg = None

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://vehicle:vehicle@localhost:5432/vehicle_analytics",
)

UPSERT_VEHICLE = """
INSERT INTO vehicles (track_id, color, first_seen, last_seen)
VALUES (%s, %s, now(), now())
ON CONFLICT (track_id)
DO UPDATE SET color = EXCLUDED.color, last_seen = now()
"""

INSERT_EVENT = """
INSERT INTO crossing_events
    (vehicle_id, color, direction, confidence, source, crossed_at)
VALUES (%s, %s, %s, %s, %s, %s)
"""


class DbWriter(threading.Thread):
    def __init__(self, event_queue: queue.Queue, dsn: str = DATABASE_URL):
        super().__init__(daemon=True, name="cpu-db-writer")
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
                if not connected:
                    connected = self._connect()
                continue

            if psycopg is None or self._conn is None:
                print(f"[event] {event}")
                continue

            try:
                with self._conn.cursor() as cur:
                    cur.execute(UPSERT_VEHICLE,
                                (event["track_id"], event.get("color")))
                    cur.execute(INSERT_EVENT, (
                        event["track_id"],
                        event.get("color"),
                        event["direction"],
                        event.get("confidence"),
                        event.get("source"),
                        event.get("crossed_at")
                        or datetime.now(timezone.utc),
                    ))
                print(f"[db] crossing: track={event['track_id']} "
                      f"color={event.get('color')} dir={event['direction']}")
            except Exception as e:  # noqa: BLE001
                print(f"[db] insert failed: {e}")
                try:
                    self._conn.close()
                except Exception:  # noqa: BLE001
                    pass
                self._connect()

    def shutdown(self):
        self._stop.set()
