import { useEffect, useRef, useState } from "react";
import Hls from "hls.js";
import { fetchStreamInfo } from "../api.js";

/**
 * Live HLS player backed by MediaMTX.
 * MediaMTX serves the camera at http://localhost:8888/<path>/index.m3u8.
 * We rewrite the host to the Vite proxy (/hls -> :8888) so it works
 * through the dev server; in production point directly at MediaMTX.
 */
export default function StreamPlayer() {
  const videoRef = useRef(null);
  const [status, setStatus] = useState("connecting…");

  useEffect(() => {
    let hls = null;
    let cancelled = false;

    (async () => {
      try {
        const info = await fetchStreamInfo();
        if (cancelled || !videoRef.current) return;

        // Convert absolute HLS URL to the dev-server proxy path.
        const src = info.hls.replace(/^https?:\/\/[^/]+/, "/hls");

        if (Hls.isSupported()) {
          hls = new Hls({ liveSyncDurationCount: 3 });
          hls.loadSource(src);
          hls.attachMedia(videoRef.current);
          hls.on(Hls.Events.MANIFEST_PARSED, () =>
            setStatus("live")
          );
          hls.on(Hls.Events.ERROR, (_e, data) => {
            if (data.fatal) setStatus("stream offline — is MediaMTX running?");
          });
        } else if (videoRef.current.canPlayType("application/vnd.apple.mpegurl")) {
          // Safari native HLS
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
  }, []);

  return (
    <div className="player">
      <video ref={videoRef} autoPlay muted playsInline controls={false} />
      <span className={`player-badge ${status === "live" ? "live" : ""}`}>
        {status}
      </span>
    </div>
  );
}
