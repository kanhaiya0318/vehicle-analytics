CREATE TABLE IF NOT EXISTS vehicle_events (
  id          BIGSERIAL PRIMARY KEY,
  run_id      UUID        NOT NULL,
  vehicle_id  BIGINT      NOT NULL,
  color       TEXT        NOT NULL DEFAULT 'unknown',
  direction   TEXT        NOT NULL,
  crossed_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (run_id, vehicle_id)
);
CREATE INDEX IF NOT EXISTS idx_vehicle_events_crossed_at ON vehicle_events (crossed_at DESC);