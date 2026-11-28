import { useMemo } from "react";

/**
 * Simple SVG/CSS column chart of hourly crossings.
 * Pure CSS — no chart library dependency.
 */
export default function HourlyChart({ series }) {
  const { hours, pivot, max } = useMemo(() => {
    const pivot = {};
    for (const p of series) {
      pivot[p.hour] = pivot[p.hour] || {};
      pivot[p.hour][p.color] = (pivot[p.hour][p.color] || 0) + p.count;
    }
    const totals = Object.values(pivot).map((o) =>
      Object.values(o).reduce((a, b) => a + b, 0)
    );
    return {
      hours: Object.keys(pivot).sort(),
      pivot,
      max: Math.max(1, ...totals),
    };
  }, [series]);

  return (
    <div className="panel">
      <h3>Crossings per hour</h3>
      {hours.length === 0 && <p className="muted">No data yet</p>}
      <div className="chart">
        {hours.map((h) => {
          const total = Object.values(pivot[h]).reduce((a, b) => a + b, 0);
          return (
            <div className="chart-col" key={h} title={`${h}: ${total}`}>
              <div
                className="chart-bar"
                style={{ height: `${(total / max) * 100}%` }}
              />
              <span className="chart-label">
                {new Date(h).toLocaleTimeString([], { hour: "2-digit" })}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
