function fmtTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export default function EventsTable({ events }) {
  return (
    <div className="panel table-panel">
      <h3>Recent crossings</h3>
      <table>
        <thead>
          <tr>
            <th>#</th><th>Vehicle</th><th>Color</th>
            <th>Direction</th><th>Confidence</th><th>Time</th>
          </tr>
        </thead>
        <tbody>
          {events.length === 0 && (
            <tr><td colSpan="6" className="muted">Waiting for detections…</td></tr>
          )}
          {events.map((e) => (
            <tr key={e.id}>
              <td>{e.id}</td>
              <td>#{e.vehicle_id}</td>
              <td>{e.color || "unknown"}</td>
              <td><span className={`dir dir-${e.direction}`}>{e.direction}</span></td>
              <td>{e.confidence != null ? `${Math.round(e.confidence * 100)}%` : "—"}</td>
              <td>{fmtTime(e.crossed_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
