// Read-only REST API for the dashboard.
//   GET /api/stats          total, per-color and per-direction counts
//   GET /api/events?limit=  most recent crossings (max 100)
// Database settings come from POSTGRES_* environment variables (see .env.example).
// Run:  node --env-file=.env backend/server.js

const express = require("express");
const cors = require("cors");
const { Pool } = require("pg");

const pool = new Pool({
  host: process.env.POSTGRES_HOST,
  port: process.env.POSTGRES_PORT,
  database: process.env.POSTGRES_DB,
  user: process.env.POSTGRES_USER,
  password: process.env.POSTGRES_PASSWORD,
});

const app = express();
app.use(cors());

// Totals: overall count, per color, per direction
app.get("/api/stats", async (_req, res) => {
  try {
    const total = await pool.query("SELECT count(*)::int AS n FROM vehicle_events");
    const colors = await pool.query(
      "SELECT color, count(*)::int AS n FROM vehicle_events GROUP BY color ORDER BY n DESC");
    const dirs = await pool.query(
      "SELECT direction, count(*)::int AS n FROM vehicle_events GROUP BY direction");
    res.json({ total: total.rows[0].n, colors: colors.rows, directions: dirs.rows });
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: "database error" });
  }
});

// Most recent crossings
app.get("/api/events", async (req, res) => {
  const limit = Math.min(parseInt(req.query.limit) || 20, 100);
  try {
    const r = await pool.query(
      "SELECT id, vehicle_id, color, direction, crossed_at " +
      "FROM vehicle_events ORDER BY id DESC LIMIT $1", [limit]);
    res.json(r.rows);
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: "database error" });
  }
});

app.listen(4000, () => console.log("API listening on http://localhost:4000"));