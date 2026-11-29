import { useCallback, useEffect, useState } from "react";
import {
  fetchVideos, fetchPublishStatus, publishVideo, unpublish,
} from "../api.js";

/**
 * Video source selector: pick an MP4 from /videos (mounted assets dir),
 * the backend publishes it to MediaMTX (live player) AND runs the
 * detection pipeline on it (live analytics). Status chips show whether
 * the publisher, pipeline and stream are actually running.
 */
export default function SourcePanel({ onChanged }) {
  const [videos, setVideos] = useState([]);
  const [active, setActive] = useState(null);
  const [status, setStatus] = useState(null);
  const [selected, setSelected] = useState("");
  const [countLine, setCountLine] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");

  const refresh = useCallback(async () => {
    try {
      const [v, s] = await Promise.all([fetchVideos(), fetchPublishStatus()]);
      setVideos(v.videos);
      setActive(v.active);
      setStatus(s);
      if (!selected && v.videos.length) {
        setSelected(v.active || v.videos[0].name);
      }
    } catch {
      /* backend may be restarting */
    }
  }, [selected]);

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 5000);
    return () => clearInterval(t);
  }, [refresh]);

  const publish = async () => {
    if (!selected) return;
    setBusy(true);
    setMsg("");
    const r = await publishVideo(selected, countLine || null);
    setMsg(r.status === "publishing" ? `publishing ${r.file}` : r.error || "failed");
    setBusy(false);
    refresh();
    onChanged?.();
  };

  const stop = async () => {
    setBusy(true);
    await unpublish();
    setMsg("stopped");
    setBusy(false);
    refresh();
    onChanged?.();
  };

  const chip = (label, ok) => (
    <span className={`chip ${ok ? "ok" : "off"}`}>
      {ok ? "●" : "○"} {label}
    </span>
  );

  return (
    <div className="panel source-panel">
      <h3>Video source</h3>
      <div className="source-row">
        <select
          value={selected}
          onChange={(e) => setSelected(e.target.value)}
          disabled={busy}
        >
          {videos.length === 0 && <option value="">(no videos in /videos)</option>}
          {videos.map((v) => (
            <option key={v.name} value={v.name}>
              {v.name} ({v.size_mb} MB){v.active ? " — LIVE" : ""}
            </option>
          ))}
        </select>
        <button onClick={publish} disabled={busy || !selected}>
          {active ? "Switch" : "Publish"}
        </button>
        {active && (
          <button className="danger" onClick={stop} disabled={busy}>
            Stop
          </button>
        )}
      </div>
      <div className="source-row">
        <input
          placeholder='counting line "x1,y1,x2,y2" (optional, e.g. 0.92,0,0.92,1)'
          value={countLine}
          onChange={(e) => setCountLine(e.target.value)}
        />
      </div>
      {status && (
        <div className="source-row chips">
          {chip("stream", status.stream_online)}
          {chip("publisher", status.publisher_running)}
          {chip("pipeline", status.pipeline_running)}
        </div>
      )}
      {msg && <div className="muted source-msg">{msg}</div>}
      <div className="muted source-hint">
        Publishing streams the video (live player) and runs vehicle
        detection + counting on it — analytics appear below automatically
        and stay scoped to that video. Add MP4s to the{" "}
        <code>assets/</code> folder to extend the list.
      </div>
    </div>
  );
}
