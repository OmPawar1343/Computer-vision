import { useEffect, useRef, useState } from "react";
import Hls from "hls.js";
import { fetchStreamInfo } from "../api.js";

/**
 * Live HLS player backed by MediaMTX.
 * The Vite proxy exposes MediaMTX under /hls and /cam (the latter covers
 * MediaMTX's cookieCheck redirect). Falls back to the direct URL on
 * browsers with native HLS (Safari).
 *
 * Props:
 *   live   — a video is currently published (from /api/publish/status)
 *   source — filename of the published video (shown on the overlay)
 * The parent remounts this component (key=source) whenever the video
 * changes, so the HLS source is always fresh.
 */
export default function StreamPlayer({ live, source }) {
  const videoRef = useRef(null);
  const [status, setStatus] = useState("connecting…");

  useEffect(() => {
    let hls = null;
    let cancelled = false;

    if (!live) {
      setStatus("offline — publish a video above");
      return;
    }

    (async () => {
      try {
        const info = await fetchStreamInfo();
        if (cancelled || !videoRef.current) return;

        const src = info.hls.replace(/^https?:\/\/[^/]+/, "/hls");

        if (Hls.isSupported()) {
          hls = new Hls({ liveSyncDurationCount: 3 });
          hls.loadSource(src);
          hls.attachMedia(videoRef.current);
          hls.on(Hls.Events.MANIFEST_PARSED, () => setStatus("live"));
          hls.on(Hls.Events.ERROR, (_e, data) => {
            if (data.fatal) setStatus("stream offline — publish a video above");
          });
        } else if (
          videoRef.current.canPlayType("application/vnd.apple.mpegurl")
        ) {
          videoRef.current.src = info.hls;
          setStatus("live");
        } else {
          setStatus("HLS not supported in this browser");
        }
      } catch (e) {
        setStatus(`backend unreachable: ${e.message}`);
      }
    })();

    return () => {
      cancelled = true;
      hls?.destroy();
    };
  }, [live]);

  return (
    <div className="player">
      <video ref={videoRef} autoPlay muted playsInline />
      <div className="player-overlay">
        <span className={`player-badge ${status === "live" ? "live" : ""}`}>
          ● {status}
        </span>
        {source && <span className="player-source">{source}</span>}
      </div>
    </div>
  );
}
