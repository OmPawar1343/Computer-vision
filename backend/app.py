"""
Vehicle Analytics Backend — FastAPI
====================================
Serves aggregated analytics + recent crossing events to the React
dashboard. Reads PostgreSQL; optionally proxies stream metadata.

Run locally:
    pip install -r requirements.txt
    uvicorn app:app --reload --port 8000

Endpoints
---------
GET /api/health      liveness
GET /api/stats       totals + breakdown by color / direction (today + all-time)
GET /api/events      recent crossing events (newest first)
GET /api/hourly      hourly counts for the last N hours (chart data)
GET /api/stream      stream URLs for the dashboard player
"""

import json
import os
import signal
import subprocess
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://vehicle:vehicle@localhost:5432/vehicle_analytics",
)
HLS_URL = os.getenv("HLS_URL", "http://localhost:8888/cam/index.m3u8")
RTSP_URL = os.getenv("RTSP_URL", "rtsp://localhost:8554/cam")

# ---- stream/pipeline control (video selector feature) ---------------
VIDEOS_DIR = Path(os.getenv("VIDEOS_DIR", "/videos"))
PIPELINE_DIR = Path(os.getenv("PIPELINE_DIR", "/cpu_pipeline"))
RTSP_PUBLISH_URL = os.getenv("RTSP_PUBLISH_URL", "rtsp://mediamtx:8554/cam")
MODEL_PATH = os.getenv("MODEL_PATH", "/cpu_pipeline/models/yolov8n.onnx")

# Per-video counting-line defaults (normalized x1,y1,x2,y2). Measured by
# scanning where vehicles actually drive in each clip — a vertical line
# must intersect their paths or nothing is ever counted. The dashboard
# can still override per publish.
DEFAULT_COUNT_LINES = {
    "traffic-flow.mp4": "0.50,0,0.50,1",   # two-way traffic, center lane
    "traffic-park.mp4": "0.90,0,0.90,1",   # cars stay right-of-center
    "person-bicycle-car.mp4": "0.15,0,0.15,1",  # vehicles enter from left edge
    # real intersection, day footage — horizontal line catches the busier
    # north-south axis (15 vs 7 crossings measured)
    "intersection-montreal.mp4": "0,0.55,1,0.55",
}

_publish_proc: subprocess.Popen | None = None
_pipeline_proc: subprocess.Popen | None = None
_active_video: str | None = None
# per-source publish session start — analytics are scoped to events
# written at/after the latest publish, so re-publishing a video shows
# fresh counts instead of accumulating forever
_sessions: dict[str, datetime] = {}


LOG_DIR = Path("/tmp/vehicle_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def _kill(proc):
    """Terminate a spawned process AND its children (ffmpeg, python)."""
    global _publish_proc, _pipeline_proc
    if not proc or proc.poll() is not None:
        return
    try:
        # start_new_session put the child in its own process group —
        # kill the whole group so no grandchildren survive.
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.send_signal(signal.SIGTERM)
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            proc.kill()


def _log(name):
    return open(LOG_DIR / name, "ab", buffering=0)


def _start_publish(video_path: Path):
    """Loop the chosen file to the MediaMTX RTSP endpoint."""
    global _publish_proc
    _kill(_publish_proc)
    _publish_proc = subprocess.Popen(
        [
            "ffmpeg", "-re", "-stream_loop", "-1", "-i", str(video_path),
            "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
            "-pix_fmt", "yuv420p", "-g", "30", "-b:v", "2M", "-an",
            "-f", "rtsp", "-rtsp_transport", "tcp", RTSP_PUBLISH_URL,
        ],
        stdout=_log("publish.log"), stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _start_pipeline(video_path: Path, count_line: str):
    """Run the CPU detection pipeline on the same file (loops on EOF)."""
    global _pipeline_proc
    _kill(_pipeline_proc)
    env = dict(os.environ)
    env.update({
        "CONF_THRESHOLD": os.getenv("CONF_THRESHOLD", "0.20"),
        "COUNT_LINE": count_line or os.getenv("COUNT_LINE", "0.5,0,0.5,1"),
        "CROSS_DEBOUNCE_FRAMES": os.getenv("CROSS_DEBOUNCE_FRAMES", "120"),
        # COCO ids: 1=bicycle 2=car 3=motorcycle 5=bus 7=truck
        "VEHICLE_CLASSES": os.getenv("VEHICLE_CLASSES", "1,2,3,5,7"),
        "SOURCE_NAME": video_path.name,
    })
    _pipeline_proc = subprocess.Popen(
        ["python", "-u", "pipeline_cpu.py",
         "--source", str(video_path), "--skip", "2",
         "--input-size", "640", "--model", MODEL_PATH],
        cwd=str(PIPELINE_DIR), env=env,
        stdout=_log("pipeline.log"), stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def db():
    return psycopg.connect(DATABASE_URL)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # verify schema exists on startup (compose mounts schema.sql for fresh DBs)
    with db() as conn, conn.cursor() as cur:
        cur.execute("SELECT 1 FROM crossing_events LIMIT 1")
    yield


app = FastAPI(title="Vehicle Analytics API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    with db() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM crossing_events")
        total = cur.fetchone()[0]
    return {"status": "ok", "total_events": total}


def _where_source(source: str | None):
    """WHERE clause scoping to a video AND its latest publish session.

    Returns (clause, params). Events written before the most recent
    /api/publish for that source are excluded — each publish is a fresh
    counting session. Sources never published (or published before this
    feature) fall back to all their events.
    """
    if not source:
        return "", ()
    clause = " WHERE source = %s"
    params: list = [source]
    start = _sessions.get(source)
    if start is not None:
        clause += " AND crossed_at >= %s"
        params.append(start)
    return clause, tuple(params)


@app.get("/api/stats")
def stats(source: str | None = Query(None)):
    """Headline metrics: totals, per-color and per-direction breakdowns.
    Pass ?source=<video> to scope analytics to one published video."""
    clause, params = _where_source(source)
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                COUNT(*)                                              AS total,
                COUNT(*) FILTER (WHERE crossed_at >= date_trunc('day', now())) AS today,
                COUNT(DISTINCT vehicle_id)                            AS unique_vehicles
            FROM crossing_events{clause}
            """,
            params,
        )
        total, today, unique = cur.fetchone()

        cur.execute(
            f"""
            SELECT COALESCE(color, 'unknown') AS color, COUNT(*) AS n
            FROM crossing_events{clause} GROUP BY 1 ORDER BY n DESC
            """,
            params,
        )
        by_color = [{"color": c, "count": n} for c, n in cur.fetchall()]

        cur.execute(
            f"""
            SELECT direction, COUNT(*) AS n
            FROM crossing_events{clause} GROUP BY 1 ORDER BY n DESC
            """,
            params,
        )
        by_direction = [{"direction": d, "count": n} for d, n in cur.fetchall()]

    return {
        "total": total,
        "today": today,
        "unique_vehicles": unique,
        "by_color": by_color,
        "by_direction": by_direction,
    }


@app.get("/api/events")
def events(limit: int = Query(50, le=500), source: str | None = Query(None)):
    """Most recent crossing events, newest first."""
    clause, params = _where_source(source)
    params = params + (limit,)
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT e.id, e.vehicle_id, e.color, e.direction,
                   e.confidence, e.crossed_at
            FROM crossing_events e{clause}
            ORDER BY e.crossed_at DESC
            LIMIT %s
            """,
            params,
        )
        cols = [d.name for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    for r in rows:
        if r["crossed_at"]:
            r["crossed_at"] = r["crossed_at"].isoformat()
        if r["confidence"] is not None:
            r["confidence"] = round(float(r["confidence"]), 3)
    return {"events": rows}


@app.get("/api/hourly")
def hourly(hours: int = Query(24, le=24 * 30),
           source: str | None = Query(None)):
    """Hourly throughput per color — feeds the dashboard chart."""
    wh = ["crossed_at >= now() - (%s || ' hours')::interval"]
    params: list = [hours]
    if source:
        wh.append("source = %s")
        params.append(source)
        start = _sessions.get(source)
        if start is not None:
            wh.append("crossed_at >= %s")
            params.append(start)
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT date_trunc('hour', crossed_at) AS hour,
                   COALESCE(color, 'unknown')     AS color,
                   COUNT(*)                       AS count
            FROM crossing_events
            WHERE {' AND '.join(wh)}
            GROUP BY 1, 2
            ORDER BY 1
            """,
            tuple(params),
        )
        rows = [
            {"hour": h.isoformat(), "color": c, "count": n}
            for h, c, n in cur.fetchall()
        ]
    return {"hours": hours, "series": rows}


@app.get("/api/stream")
def stream():
    """Stream URLs the dashboard player can use (HLS via MediaMTX)."""
    return {
        "hls": HLS_URL,
        "rtsp": RTSP_URL,
        "webrtc": "http://localhost:8889/cam",
    }


# ----------------------------------------------------------------------
# Video selector — pick an MP4, publish it to MediaMTX AND run the
# detection pipeline on it so the dashboard shows live car analytics.
# ----------------------------------------------------------------------

class PublishRequest(BaseModel):
    file: str
    count_line: str | None = None   # e.g. "0.92,0,0.92,1"


@app.get("/api/videos")
def list_videos():
    """Available video files + which one is currently published."""
    files = []
    if VIDEOS_DIR.is_dir():
        for p in sorted(VIDEOS_DIR.glob("*.mp4")):
            files.append({
                "name": p.name,
                "size_mb": round(p.stat().st_size / 1e6, 1),
                "active": p.name == _active_video,
            })
    return {"videos": files, "active": _active_video}


@app.post("/api/publish")
def publish(req: PublishRequest):
    """Start streaming + analysing the selected video."""
    global _active_video
    # path-safety: basename only, must exist in VIDEOS_DIR
    name = os.path.basename(req.file)
    video = VIDEOS_DIR / name
    if not video.is_file():
        return {"status": "error", "error": f"{name} not found in {VIDEOS_DIR}"}

    count_line = (req.count_line or DEFAULT_COUNT_LINES.get(name)
                  or os.getenv("COUNT_LINE", "0.5,0,0.5,1"))
    _start_publish(video)
    _start_pipeline(video, count_line)
    _active_video = name
    _sessions[name] = datetime.now(timezone.utc)
    return {"status": "publishing", "file": name, "count_line": count_line}


@app.post("/api/unpublish")
def unpublish():
    global _active_video
    _kill(_publish_proc)
    _kill(_pipeline_proc)
    _active_video = None
    return {"status": "stopped"}


def _stream_online() -> bool:
    """Probe the MediaMTX HLS endpoint — 200 means a publisher is live.
    (The :9997 control API requires auth, so we check the stream itself.)"""
    try:
        with urllib.request.urlopen(
            "http://mediamtx:8888/cam/index.m3u8", timeout=3
        ) as r:
            return r.status == 200
    except Exception:
        return False


@app.get("/api/publish/status")
def publish_status():
    pub = _publish_proc is not None and _publish_proc.poll() is None
    pipe = _pipeline_proc is not None and _pipeline_proc.poll() is None
    return {
        "active": _active_video,
        "publisher_running": pub,
        "pipeline_running": pipe,
        "stream_online": _stream_online() if pub else False,
    }
