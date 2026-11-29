const PALETTE = {
  red: "#e74c3c", blue: "#3498db", white: "#ecf0f1", black: "#2c3e50",
  silver: "#95a5a6", gray: "#7f8c8d", green: "#2ecc71", brown: "#a0522d",
  yellow: "#f1c40f", purple: "#9b59b6", brown: "#a0522d", unknown: "#bdc3c7",
};

/** Horizontal bar breakdown — used for both color and direction stats. */
export default function Breakdown({ title, items, keyName }) {
  const max = Math.max(1, ...items.map((i) => i.count));
  return (
    <div className="panel">
      <h3>{title}</h3>
      {items.length === 0 && <p className="muted">No data yet</p>}
      {items.map((i) => {
        const name = i[keyName];
        return (
          <div className="bar-row" key={name}>
            <span className="bar-label">
              <i
                className="dot"
                style={{ background: PALETTE[name] || "#3498db" }}
              />
              {name}
            </span>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{
                  width: `${(i.count / max) * 100}%`,
                  background: PALETTE[name] || "#3498db",
                }}
              />
            </div>
            <span className="bar-count">{i.count}</span>
          </div>
        );
      })}
    </div>
  );
}
