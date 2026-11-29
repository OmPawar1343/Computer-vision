import { useCallback, useEffect, useState } from "react";
import {
  fetchStats, fetchEvents, fetchHourly, fetchPublishStatus,
} from "./api.js";
import StatCard from "./components/StatCard.jsx";
import Breakdown from "./components/Breakdown.jsx";
import EventsTable from "./components/EventsTable.jsx";
import HourlyChart from "./components/HourlyChart.jsx";
import StreamPlayer from "./components/StreamPlayer.jsx";
import SourcePanel from "./components/SourcePanel.jsx";

const POLL_MS = 2000;

export default function App() {
  const [stats, setStats] = useState(null);
  const [events, setEvents] = useState([]);
  const [hourly, setHourly] = useState([]);
  const [source, setSource] = useState(null);   // video filename analytics are scoped to
  const [live, setLive] = useState(false);      // is a video currently published
  const [error, setError] = useState(null);
  const [lastUpdate, setLastUpdate] = useState(null);

  // track which video is published — analytics are scoped to it.
  // `source` is STICKY: when the stream stops we keep showing that
  // video's own numbers instead of jumping to all-sources totals.
  useEffect(() => {
    const poll = async () => {
      try {
        const d = await fetchPublishStatus();
        if (d.active) setSource(d.active);
        setLive(!!d.active);
      } catch { /* backend restarting */ }
    };
    poll();
    const t = setInterval(poll, 4000);
    return () => clearInterval(t);
  }, []);

  const refresh = useCallback(async () => {
    try {
      const [s, e, h] = await Promise.all([
        fetchStats(source),
        fetchEvents(50, source),
        fetchHourly(24, source),
      ]);
      setStats(s);
      setEvents(e.events);
      setHourly(h.series);
      setLastUpdate(new Date());
      setError(null);
    } catch (err) {
      setError(err.message);
    }
  }, [source]);

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, POLL_MS);
    return () => clearInterval(t);
  }, [refresh]);

  const scopeLabel = source
    ? ` — ${source}${live ? "" : " (stopped)"}`
    : " — all sources";

  return (
    <div className="app">
      <header>
        <h1>Vehicle Analytics{scopeLabel}</h1>
        <div className="header-meta">
          {error && <span className="error">API: {error}</span>}
          {lastUpdate && (
            <span className="muted">
              updated {lastUpdate.toLocaleTimeString()}
            </span>
          )}
        </div>
      </header>

      <SourcePanel onChanged={refresh} />

      <section className="stats-row">
        <StatCard label="Total crossings" value={stats?.total} />
        <StatCard label="Today" value={stats?.today} />
        <StatCard label="Unique vehicles" value={stats?.unique_vehicles} />
        <StatCard
          label="Top color"
          value={stats?.by_color?.[0]?.color ?? "—"}
          sub={stats?.by_color?.[0] ? `${stats.by_color[0].count} crossings` : null}
        />
      </section>

      <main className="grid">
        <div className="left">
          {/* key remounts the player whenever the published video changes
              so hls.js always loads the fresh stream */}
          <StreamPlayer key={source ?? "none"} live={live} source={source} />
          <HourlyChart series={hourly} />
        </div>
        <div className="right">
          <Breakdown title="By color" items={stats?.by_color ?? []} keyName="color" />
          <Breakdown
            title="By direction"
            items={stats?.by_direction ?? []}
            keyName="direction"
          />
          <EventsTable events={events} />
        </div>
      </main>
    </div>
  );
}
