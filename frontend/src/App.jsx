import { useCallback, useEffect, useState } from "react";
import { fetchStats, fetchEvents, fetchHourly } from "./api.js";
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
  const [error, setError] = useState(null);
  const [lastUpdate, setLastUpdate] = useState(null);

  const refresh = useCallback(async () => {
    try {
      const [s, e, h] = await Promise.all([
        fetchStats(),
        fetchEvents(50),
        fetchHourly(24),
      ]);
      setStats(s);
      setEvents(e.events);
      setHourly(h.series);
      setLastUpdate(new Date());
      setError(null);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, POLL_MS);
    return () => clearInterval(t);
  }, [refresh]);

  return (
    <div className="app">
      <header>
        <h1>Vehicle Analytics</h1>
        <div className="header-meta">
          {error && <span className="error">API: {error}</span>}
          {lastUpdate && (
            <span className="muted">
              updated {lastUpdate.toLocaleTimeString()}
            </span>
          )}
        </div>
      </header>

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
          <SourcePanel onChanged={refresh} />
          <StreamPlayer />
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
