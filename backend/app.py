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
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://vehicle:vehicle@localhost:5432/vehicle_analytics",
)
HLS_URL = os.getenv("HLS_URL", "http://localhost:8888/cam/index.m3u8")
RTSP_URL = os.getenv("RTSP_URL", "rtsp://localhost:8554/cam")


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
