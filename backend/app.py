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

import os
import signal
import subprocess
from contextlib import asynccontextmanager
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

_publish_proc: subprocess.Popen | None = None
_pipeline_proc: subprocess.Popen | None = None
_active_video: str | None = None


def _kill(proc):
    if proc and proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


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
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _start_pipeline(video_path: Path, count_line: str):
    """Run the CPU detection pipeline on the same file (loops on EOF)."""
    global _pipeline_proc
    _kill(_pipeline_proc)
    env = dict(os.environ)
    env.update({
        "CONF_THRESHOLD": os.getenv("CONF_THRESHOLD", "0.25"),
        "COUNT_LINE": count_line or os.getenv("COUNT_LINE", "0.5,0,0.5,1"),
        "CROSS_DEBOUNCE_FRAMES": os.getenv("CROSS_DEBOUNCE_FRAMES", "120"),
        "VEHICLE_CLASSES": os.getenv("VEHICLE_CLASSES", "2,3,5,7"),
    })
    _pipeline_proc = subprocess.Popen(
        ["python", "-u", "pipeline_cpu.py",
         "--source", str(video_path), "--skip", "2",
         "--input-size", "640", "--model", MODEL_PATH],
        cwd=str(PIPELINE_DIR), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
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


@app.get("/api/stats")
def stats():
    """Headline metrics: totals, per-color and per-direction breakdowns."""
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*)                                              AS total,
                COUNT(*) FILTER (WHERE crossed_at >= date_trunc('day', now())) AS today,
                COUNT(DISTINCT vehicle_id)                            AS unique_vehicles
            FROM crossing_events
            """
        )
        total, today, unique = cur.fetchone()

        cur.execute(
            """
            SELECT COALESCE(color, 'unknown') AS color, COUNT(*) AS n
            FROM crossing_events GROUP BY 1 ORDER BY n DESC
            """
        )
        by_color = [{"color": c, "count": n} for c, n in cur.fetchall()]

        cur.execute(
            """
            SELECT direction, COUNT(*) AS n
            FROM crossing_events GROUP BY 1 ORDER BY n DESC
            """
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
def events(limit: int = Query(50, le=500)):
    """Most recent crossing events, newest first."""
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT e.id, e.vehicle_id, e.color, e.direction,
                   e.confidence, e.crossed_at
            FROM crossing_events e
            ORDER BY e.crossed_at DESC
            LIMIT %s
            """,
            (limit,),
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
def hourly(hours: int = Query(24, le=24 * 30)):
    """Hourly throughput per color — feeds the dashboard chart."""
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT date_trunc('hour', crossed_at) AS hour,
                   COALESCE(color, 'unknown')     AS color,
                   COUNT(*)                       AS count
            FROM crossing_events
            WHERE crossed_at >= now() - (%s || ' hours')::interval
            GROUP BY 1, 2
            ORDER BY 1
            """,
            (hours,),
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

    _start_publish(video)
    _start_pipeline(video, req.count_line or "")
    _active_video = name
    return {"status": "publishing", "file": name,
            "count_line": req.count_line or os.getenv("COUNT_LINE", "0.5,0,0.5,1")}


@app.post("/api/unpublish")
def unpublish():
    global _active_video
    _kill(_publish_proc)
    _kill(_pipeline_proc)
    _active_video = None
    return {"status": "stopped"}


@app.get("/api/publish/status")
def publish_status():
    return {
        "active": _active_video,
        "publisher_running": _publish_proc is not None and _publish_proc.poll() is None,
        "pipeline_running": _pipeline_proc is not None and _pipeline_proc.poll() is None,
    }
