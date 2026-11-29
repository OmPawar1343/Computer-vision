-- =====================================================================
-- Vehicle Analytics — PostgreSQL schema
-- One row per line-crossing event, written by the DeepStream probe.
-- =====================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS vehicles (
    id          SERIAL PRIMARY KEY,
    track_id    INTEGER NOT NULL UNIQUE,          -- tracker-assigned ID
    color       VARCHAR(32),                      -- primary color class
    first_seen  TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS crossing_events (
    id          BIGSERIAL PRIMARY KEY,
    vehicle_id  INTEGER NOT NULL REFERENCES vehicles(track_id),
    color       VARCHAR(32),
    direction   VARCHAR(16) NOT NULL,             -- 'north' | 'south' | 'east' | 'west'
    confidence  REAL,
    source      VARCHAR(128),                     -- video file / stream name
    crossed_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Analytics indexes
CREATE INDEX IF NOT EXISTS idx_events_time    ON crossing_events (crossed_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_color   ON crossing_events (color);
CREATE INDEX IF NOT EXISTS idx_events_vehicle ON crossing_events (vehicle_id);
CREATE INDEX IF NOT EXISTS idx_events_source  ON crossing_events (source);

-- Convenience view: hourly throughput per color
CREATE OR REPLACE VIEW hourly_counts AS
SELECT
    date_trunc('hour', crossed_at) AS hour,
    COALESCE(color, 'unknown')     AS color,
    direction,
    COUNT(*)                       AS crossings
FROM crossing_events
GROUP BY 1, 2, 3
ORDER BY 1 DESC;
