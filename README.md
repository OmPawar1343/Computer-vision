# Real-Time Vehicle Analytics Pipeline

End-to-end computer-vision pipeline: **live RTSP ingestion → DeepStream
inference (detect → track → classify color) → line-cross counting →
PostgreSQL persistence → live React dashboard.**

Built for the Elansol Technologies Computer Vision Internship assignment.

```
 camera/MP4 ──ffmpeg──▶ MediaMTX (RTSP :8554 / HLS :8888)
                              │  rtsp://…/cam
                              ▼
                    DeepStream pipeline (Python + GStreamer)
                    ┌──────────────────────────────────────────┐
                    │ nvstreammux → nvinfer (vehicle detect)   │
                    │ → nvtracker (NvDCF IDs)                  │
                    │ → nvinfer (color classify on crops)      │
                    │ → probe: line-cross + async DB writer    │
                    └──────────────────────────────────────────┘
                              │ INSERT (background thread)
                              ▼
                    PostgreSQL ──▶ FastAPI (:8000) ──▶ React (:5173)
```

---

## 1. Prerequisites

| Component | Requirement |
|---|---|
| OS for DeepStream | **Linux + NVIDIA GPU** (DeepStream does not run on Windows/macOS). On Windows use **WSL2 + NVIDIA CUDA** or a Linux machine/cloud GPU. |
| Docker | Docker Desktop / Docker Engine (for MediaMTX, PostgreSQL, backend, frontend) |
| ffmpeg | `winget install ffmpeg` / `apt install ffmpeg` — to publish the test video |
| Node.js 18+ | for the React dashboard (or use the `frontend` compose service) |
| Python 3.10+ | backend + scripts |

> **Why Docker for DeepStream?** The official
> `nvcr.io/nvidia/deepstream` image contains the full SDK (GStreamer,
> TensorRT, all `nvinfer`/`nvtracker` plugins). Building it yourself on
> bare metal is painful — always use the container.

---

## 2. Quick start (Phase 1 — Ingestion)

```bash
# 1. Start MediaMTX + PostgreSQL + backend + frontend
docker compose up -d mediamtx postgres backend frontend

# 2. Verify MediaMTX API is up
curl http://localhost:9997/v3/paths/list

# 3. Publish a looping traffic video to RTSP
./scripts/push_video.sh /path/to/traffic.mp4 cam
# or any MP4 you have; ffmpeg re-encodes it and loops forever.

# 4. Verify the stream
#    - RTSP:  open rtsp://localhost:8554/cam in VLC
#    - HLS:   open http://localhost:8888/cam/index.m3u8 in VLC/browser
```

The video file is **not** committed — use any road/traffic MP4 (e.g. a
download from a public traffic-cam dataset). For live cameras, point
ffmpeg at the camera's RTSP URL instead of `-i file` (see
`scripts/push_video.sh`).

---

## 3. Phase 2 — DeepStream pipeline

### 3.1 Models

The detector uses **TrafficCamNet** (vehicle classes: car, motorcycle,
bus, truck — exactly what we count). Grab the DeepStream sample models:

```bash
# Inside any DeepStream container or on the DeepStream host:
cd /opt/nvidia/deepstream/deepstream/samples/models/TrafficCamNet
# copy into this repo:
cp -r . <repo>/deepstream/models/TrafficCamNet/
```

The tracker needs its bundled model files
(`classifier_model.engine`, `classifier_list.txt.batched`) — copy from
`/opt/nvidia/deepstream/deepstream/samples/models/` (Tracker sample dir)
into `deepstream/models/` and fix paths in
`config/config_tracker_NvDCF_ll.txt` if needed.

### 3.2 Color classifier (secondary nvinfer)

The secondary `nvinfer` (`config_classifier.txt`) runs **only on the
vehicle bounding boxes** produced by the primary detector
(`infer-on-gie-id=1`, `operate-on-class-ids=3;4;5;6`). It needs a
9-class color ONNX model:

```bash
# 1. Train/export ONNX (any machine with torch)
python deepstream/models/train_color_classifier.py \
    --data /path/to/cropped_vehicle_images \
    --out deepstream/models/color_classifier.onnx

# 2. Build the TensorRT engine inside the DeepStream container
trtexec --onnx=color_classifier.onnx \
        --saveEngine=color_classifier.onnx_b1_gpu0_fp16.engine --fp16
```

For the demo, any 96×96 RGB classifier producing the 9 logits in
`labels_color.txt` order works. If you don't have a color dataset yet,
a pretrained place-holder model keeps the pipeline running (colors will
just be less accurate).

### 3.3 Run the pipeline

```bash
# From the repo root — uses the DeepStream SDK container:
./scripts/run_deepstream.sh --display        # with annotated video window
./scripts/run_deepstream.sh                  # headless (fakesink)
```

Key environment variables (see `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `RTSP_URL` | `rtsp://localhost:8554/cam` | stream source |
| `DATABASE_URL` | local postgres DSN | where events are written |
| `COUNT_LINE` | `0.5,0,0.5,1` | counting line, normalized coords `x1,y1,x2,y2` |
| `VEHICLE_CLASS_IDS` | `3,4,5,6` | which detector classes count as vehicles |
| `CROSS_DEBOUNCE_FRAMES` | `10` | min frames between same-track crossings |

### 3.4 Pipeline configuration details

| File | Role |
|---|---|
| `deepstream/pipeline.py` | Builds the GStreamer pipeline string, attaches probes |
| `deepstream/probes/analytics_probe.py` | Line-cross detection (uses tracker `object_id`), direction, async DB writer thread |
| `config/config_detector.txt` | Primary `nvinfer` — TrafficCamNet detector, NMS cluster mode |
| `config/config_classifier.txt` | Secondary `nvinfer` — color classifier on vehicle ROIs (`infer-on-gie-id`) |
| `config/config_tracker_NvDCF.txt` (+`_ll`) | NvDCF multi-object tracker — assigns the unique IDs that prevent double counting |

**Why the tracker is mandatory:** the probe keys all state on
`obj_meta.object_id` (assigned by `nvtracker`). A vehicle crossing the
line produces exactly one sign-flip event per track; the same car
oscillating on the line can't double-count thanks to
`CROSS_DEBOUNCE_FRAMES`.

**Alternative:** DeepStream also ships `nvdsanalytics`, which can draw
lines on the OSD and emit its own crossing metadata — the custom probe
was chosen because it additionally captures direction + color and writes
to Postgres in one place.

---

## 3b. CPU fallback pipeline (no GPU required)

`cpu_pipeline/` mirrors the DeepStream stages 1:1 using only CPU libs —
useful for development, CI, or machines without an NVIDIA GPU:

```
RTSP/file ──▶ YOLOv8n (onnxruntime) ──▶ IoU tracker (IDs)
          ──▶ HSV color classifier ──▶ line-cross counter
          ──▶ same async Postgres writer ──▶ same dashboard
```

```bash
pip install -r cpu_pipeline/requirements.txt
python cpu_pipeline/pipeline_cpu.py \
    --source ../assets/traffic-park.mp4 \
    --skip 2 --input-size 640
# add --show for an annotated preview window (q to quit)
```

| Flag / env | Default | Meaning |
|---|---|---|
| `--source` / `RTSP_URL` | `rtsp://localhost:8554/cam` | stream or file path |
| `--skip N` | 1 | detect every N frames (CPU throughput) |
| `--input-size` | 640 | model input (model is fixed 640×640) |
| `CONF_THRESHOLD` | 0.35 | detector score cutoff |
| `COUNT_LINE` | `0.5,0,0.5,1` | counting line, normalized `x1,y1,x2,y2` |
| `VEHICLE_CLASSES` | `2,3,5,7` | COCO ids: car, motorcycle, bus, truck |
| `CROSS_DEBOUNCE_FRAMES` | 15 | min frames between same-track crossings |

**Placing the counting line:** the line must actually intersect vehicle
paths. Trace detections first — e.g. run with `--show` and watch where
cars drive, then set `COUNT_LINE` to a vertical (`x1=x2`) or horizontal
(`y1=y2`) segment across that lane. Direction is derived automatically:
vertical line → east/west, horizontal → north/south.

**Test videos** (`assets/` is gitignored — re-download):

```bash
curl -L -o assets/traffic-park.mp4 \
  https://samplelib.com/mp4/sample-15s-720p.mp4
curl -L -o assets/traffic-flow.mp4 \
  https://samplelib.com/mp4/sample-20s-720p.mp4
python scripts/generate_sample_video.py --out assets/sample_traffic.mp4
```

**Which test video for the demo?** Measured detection rates (frames
containing vehicles / sampled):

| Video | Vehicle frames | Auto COUNT_LINE (dashboard default) |
|---|---|---|
| `traffic-flow.mp4` | ~78% — dense traffic, cars+buses+trucks, both directions | `0.5,0,0.5,1` |
| `intersection-montreal.mp4` | ~36% — real intersection, day footage, colorful cars, N+S+E+W | `0,0.55,1,0.55` |
| `traffic-park.mp4` | ~40% — sparse, right side of frame (x≈0.61–0.95) | `0.90,0,0.90,1` |
| `person-bicycle-car.mp4` | ~10% — vehicles enter from left edge only | `0.15,0,0.15,1` |

> `car-detection.mp4` and `sample_traffic.mp4` were removed — YOLOv8n
> finds essentially no vehicles in them (the former has ~1 detection in
> 30 s, the latter is synthetic shapes).

> The backend ships these per-video defaults (`DEFAULT_COUNT_LINES` in
> `backend/app.py`) so every dropdown choice counts correctly out of the
> box; the count-line field in the dashboard still overrides them.
> **Each Publish starts a fresh analytics session** — re-publishing a
> video resets its totals to zero instead of accumulating old events.

> RTSP note: OpenCV's RTSP client is fragile with MediaMTX (frame
> discards under CPU load). For the CPU demo, feed the MP4 file directly
> — the pipeline loops it automatically. RTSP consumption is handled by
> the DeepStream path on GPU machines.

---

## 4. Phase 3 — Persistence

Schema is auto-loaded by the postgres container (`db/schema.sql`):

- `vehicles` — one row per tracker ID (upserted on each sighting)
- `crossing_events` — every line crossing: `vehicle_id, color,
  direction, confidence, source, crossed_at`
  - `source` = the video filename / stream name that produced the event,
    so analytics are **scoped per published video** — switching the
    dashboard's video selector shows fresh numbers for that source.
- `hourly_counts` — convenience view for analytics

All API endpoints accept `?source=<filename>` to filter; the dashboard
does this automatically for the currently published video (header shows
`Vehicle Analytics — <filename>`).

The probe's `DbWriter` is a daemon thread consuming a bounded queue —
GStreamer frames never block on the DB. Writes are batched per event as
a single transaction (vehicle upsert + event insert). To swap in
**ZeroMQ** instead, replace `DbWriter.run()`'s `psycopg` block with a
`zmq` PUSH socket — the probe interface stays identical.

Verify data is landing:

```bash
docker exec -it vehicle_db psql -U vehicle -d vehicle_analytics \
  -c "SELECT * FROM crossing_events ORDER BY crossed_at DESC LIMIT 10;"
```

---

## 5. Phase 4 — Dashboard

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
```

(or just `docker compose up -d frontend` — it's already wired in compose.)

The dashboard polls the FastAPI backend every 2 s and shows:

- **Video source panel** — pick any MP4 from `assets/`, hit *Publish*:
  the backend streams it through MediaMTX (live player) AND runs the
  CPU detection pipeline on it, so live car analytics start flowing
  immediately. Optional counting-line override per video. Analytics are
  scoped to the active source — publishing a different video resets the
  dashboard numbers to that video's own counts.

- **Stat cards** — total crossings, today, unique vehicles, top color
- **Live HLS player** — MediaMTX stream with tracking overlay
  (`nvdsosd` draws boxes + track IDs in the pipeline)
- **Color / direction breakdowns** — live bar charts
- **Recent crossings table** — newest events with confidence + timestamp
- **Hourly chart** — throughput over the last 24 h

Backend endpoints (`backend/app.py`):

| Endpoint | Returns |
|---|---|
| `GET /api/stats` | totals + by-color + by-direction breakdowns |
| `GET /api/events?limit=` | recent crossing events |
| `GET /api/hourly?hours=` | time series for the chart |
| `GET /api/stream` | HLS/WebRTC URLs |
| `GET /api/health` | liveness + row count |

Run the backend standalone (outside compose):

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

---

## 6. Repository layout

```
├── docker-compose.yml          # mediamtx + postgres + backend + frontend
├── mediamtx/mediamtx.yml       # RTSP→HLS/WebRTC broker config
├── db/schema.sql               # vehicles / crossing_events / hourly_counts
├── deepstream/
│   ├── pipeline.py             # GStreamer pipeline builder + probe attach
│   ├── probes/analytics_probe.py  # line-cross counting + async DB writer
│   ├── config/                 # nvinfer ×2, nvtracker NvDCF configs, labels
│   └── models/                 # model dir + color-classifier training script
├── backend/app.py              # FastAPI analytics API
├── frontend/                   # React + Vite dashboard
└── scripts/
    ├── push_video.sh           # ffmpeg → looping RTSP publisher
    └── run_deepstream.sh       # launch pipeline inside DS SDK container
```

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `docker: Error response … could not select device driver` | install **nvidia-container-toolkit**; verify `docker run --gpus all nvidia/cuda:12.0.0-base nvidia-smi` |
| Pipeline can't reach RTSP | inside container use `rtsp://host.docker.internal:8554/cam` on Docker Desktop, or the mediamtx container IP on Linux |
| No color labels in DB | secondary nvinfer engine missing → build `color_classifier.onnx_*.engine` with `trtexec` |
| Vehicles not counted | check `VEHICLE_CLASS_IDS` matches your detector's label order; verify `COUNT_LINE` coords; watch `[count]` probe logs |
| Dashboard empty | `curl localhost:8000/api/health`; ensure pipeline is writing events (`docker logs` / psql check above) |
| HLS player black | MediaMTX only produces HLS when a stream is published — run `push_video.sh` first |
| Counts explode into the thousands | the CPU pipeline paces file sources to native FPS so the EOF loop can't recount faster than realtime; if you run it manually without the backend, keep that pacing (it is automatic) |
| Stop doesn't kill everything | the backend kills the whole process group; check `/api/publish/status` → `publisher_running`/`pipeline_running`/`stream_online` |

**Pipeline/publisher logs** (inside the backend container):
`docker exec vehicle_backend tail -f /tmp/vehicle_logs/pipeline.log`
`docker exec vehicle_backend tail -f /tmp/vehicle_logs/publish.log`

## 8. Known limitations / extension ideas

- Single stream, single counting line (extend `COUNT_LINE` to a list for
  multi-zone counting; direction logic already supports it).
- Color classes are coarse (9 colors); can be extended by retraining.
- Night/IR footage degrades color classification — consider HSV-histogram
  fallback in the probe.
- WebRTC (low-latency) is enabled in MediaMTX; the dashboard uses HLS
  (~1–3 s latency) which is sufficient for analytics.
