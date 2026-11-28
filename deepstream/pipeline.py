#!/usr/bin/env python3
"""
Real-Time Vehicle Analytics Pipeline — DeepStream 6.3/7.x (Python)
====================================================================

Pipeline topology:

  rtspsrc (MediaMTX)
      -> nvstreammux
      -> nvinfer        # PRIMARY: vehicle detection  (TrafficCamNet / YOLO)
      -> nvtracker      # NvDCF — unique track IDs, required for counting
      -> nvinfer        # SECONDARY: color classification on vehicle crops
                        #           (infer-on-gie-id -> runs per-object)
      -> [probe: line-crossing counter + async DB writer]
      -> nvvideoconvert -> nvdsosd -> encoder -> display / filesink

Usage:
    python3 pipeline.py \
        --rtsp rtsp://localhost:8554/cam \
        --config deepstream/config \
        --display            # autovideosink (omit for headless fakesink)

Environment:
    DATABASE_URL   postgresql://vehicle:vehicle@localhost:5432/vehicle_analytics
    COUNT_LINE     "x1,y1,x2,y2" normalized coords of the counting line
                   (default: vertical line at x=0.5 -> 'east'/'west' crossings)
    LOG_LEVEL      DEBUG|INFO|WARNING
"""

import argparse
import os
import sys

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib  # noqa: E402

from probes.analytics_probe import AnalyticsProbe  # noqa: E402

Gst.init(None)


def bus_call(bus, message, loop):
    t = message.type
    if t == Gst.MessageType.EOS:
        print("[pipeline] EOS — shutting down")
        loop.quit()
    elif t == Gst.MessageType.ERROR:
        err, dbg = message.parse_error()
        print(f"[pipeline] ERROR: {err.message} ({dbg})")
        loop.quit()
    elif t == Gst.MessageType.WARNING:
        err, dbg = message.parse_warning()
        print(f"[pipeline] WARNING: {err.message}")
    return True


def parse_line(env_value: str):
    """Parse 'x1,y1,x2,y2' normalized coords into a dict."""
    parts = [float(p) for p in env_value.split(",")]
    x1, y1, x2, y2 = parts
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def build_pipeline(args, cfgdir: str):
    """Assemble the GStreamer pipeline string."""
    p = (
        # ---- source: pull RTSP stream published to MediaMTX ----
        "rtspsrc location={rtsp} latency=100 ! "
        "rtph264depay ! h264parse ! nvv4l2decoder ! "
        # ---- batch into nvstreammux ----
        "m.sink_0 nvstreammux name=m batch-size=1 width={w} height={h} "
        "batched-push-timeout=40000 ! "
        # ---- PRIMARY inference: vehicle detection ----
        "nvinfer config-file-path={cfg}/config_detector.txt "
        "batch-size=1 unique-id=1 ! "
        # ---- tracker: NvDCF (assigns persistent object IDs) ----
        "nvtracker config-file-path={cfg}/config_tracker_NvDCF.txt "
        "batch-size=1 ll-config-file={cfg}/config_tracker_NvDCF_ll.txt "
        "ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so "
        "tracker-width=960 tracker-height=544 ! "
        # ---- SECONDARY inference: color on vehicle crops only ----
        "nvinfer config-file-path={cfg}/config_classifier.txt "
        "batch-size=1 unique-id=2 ! "
        # ---- probes: counting + DB persistence ----
        "nvstreamdemux name=demux "
        "demux.src_0 ! "
        "queue ! nvvideoconvert ! "
        "nvdsosd ! "
        "nvvideoconvert ! video/x-raw,format=I420 ! "
        "{sink} "
        "m.src_0 demux.sink_0"
    ).format(
        rtsp=args.rtsp,
        cfg=cfgdir,
        w=args.width,
        h=args.height,
        sink="autovideosink sync=false" if args.display else "fakesink sync=false",
    )
    return p


def attach_probes(pipeline, probe: AnalyticsProbe):
    """Attach the counting/DB probe right after nvtracker so it sees
    tracker-assigned object IDs (before secondary inference metadata
    ordering concerns — classifier meta is attached to the same obj)."""
    # Find the SECONDARY nvinfer src pad (its srcpad feeds demux). Attach
    # the analytics probe there so both detection + tracker + classification
    # metadata are present on the buffer.
    for el in pipeline.iterate_elements():
        factory = el.get_factory()
        if factory and factory.get_name() == "nvinfer":
            unique_id = el.get_property("unique-id")
            if unique_id == 2:  # secondary classifier
                sinkpad = el.get_static_pad("src")
                sinkpad.add_probe(
                    Gst.PadProbeType.BUFFER, probe.gst_probe_callback, None
                )
                print("[pipeline] analytics probe attached after classifier nvinfer")


def main():
    ap = argparse.ArgumentParser(description="Vehicle analytics DeepStream pipeline")
    ap.add_argument("--rtsp", default=os.getenv("RTSP_URL", "rtsp://localhost:8554/cam"))
    ap.add_argument("--config", default="deepstream/config")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=544)
    ap.add_argument("--display", action="store_true", help="show annotated video")
    args = ap.parse_args()

    cfgdir = os.path.abspath(args.config)
    for f in [
        "config_detector.txt",
        "config_classifier.txt",
        "config_tracker_NvDCF.txt",
        "config_tracker_NvDCF_ll.txt",
    ]:
        if not os.path.exists(os.path.join(cfgdir, f)):
            print(f"[pipeline] missing config: {cfgdir}/{f}")
            sys.exit(1)

    count_line = parse_line(os.getenv("COUNT_LINE", "0.5,0,0.5,1"))
    probe = AnalyticsProbe(count_line=count_line)

    pipeline_str = build_pipeline(args, cfgdir)
    print(f"[pipeline] launching:\n{pipeline_str}")

    pipeline = Gst.parse_launch(pipeline_str)
    attach_probes(pipeline, probe)

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)

    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.set_state(Gst.State.NULL)
        probe.shutdown()


if __name__ == "__main__":
    main()
