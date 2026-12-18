import VideoPlayer from "./VideoPlayer";
import { useEffect, useState } from "react";
import "./App.css";

// Dashboard: polls the Express API every 2 seconds and shows the live video,
// totals, color breakdown and the most recent crossings.
const API = import.meta.env.VITE_API_URL || "http://localhost:4000";

// Swatch/bar colors for each class the color classifier can output.
const COLORS = {
  black: "#222", white: "#f2f2f2", silver: "#c0c0c0", grey: "#808080",
  red: "#e03131", blue: "#1c7ed6", green: "#2f9e44", yellow: "#fab005",
  orange: "#f76707", brown: "#8d5a2b", other: "#be4bdb", unknown: "#555",
};

export default function App() {
  const [stats, setStats] = useState({ total: 0, colors: [], directions: [] });
  const [events, setEvents] = useState([]);
  const [online, setOnline] = useState(false);

  useEffect(() => {
    async function load() {
      try {
        const [s, e] = await Promise.all([
          fetch(`${API}/api/stats`).then((r) => r.json()),
          fetch(`${API}/api/events?limit=15`).then((r) => r.json()),
        ]);
        setStats(s);
        setEvents(e);
        setOnline(true);
      } catch {
        setOnline(false);
      }
    }
    load();
    const t = setInterval(load, 2000);   // refresh every 2 seconds
    return () => clearInterval(t);
  }, []);

  const dir = (d) => stats.directions.find((x) => x.direction === d)?.n ?? 0;
  const max = Math.max(1, ...stats.colors.map((c) => c.n));

  return (
    <div className="wrap">
      <header>
        <h1>Vehicle Analytics</h1>
        <span className="status">
          <span className="dot" style={{ background: online ? "#3fb950" : "#f85149" }} />
          {online ? "Live" : "API offline"}
        </span>
      </header>

      <div className="panel">
        <h2>Live feed (detections)</h2>
        <VideoPlayer />
      </div>

      <div className="cards">
        <div className="card"><div className="n">{stats.total}</div><div className="l">Total vehicles</div></div>
        <div className="card"><div className="n">{dir("down")}</div><div className="l">Toward camera (down)</div></div>
        <div className="card"><div className="n">{dir("up")}</div><div className="l">Away from camera (up)</div></div>
      </div>

      <div className="panel">
        <h2>By color</h2>
        {stats.colors.length === 0 && <div className="status">No data yet</div>}
        {stats.colors.map((c) => (
          <div className="bar-row" key={c.color}>
            <span className="name">{c.color}</span>
            <div className="bar" style={{ width: `${(c.n / max) * 60}%`, background: COLORS[c.color] || "#555" }} />
            <span>{c.n}</span>
          </div>
        ))}
      </div>

      <div className="panel">
        <h2>Recent crossings</h2>
        <table>
          <thead><tr><th>ID</th><th>Vehicle</th><th>Color</th><th>Direction</th><th>Time</th></tr></thead>
          <tbody>
            {events.map((ev) => (
              <tr key={ev.id}>
                <td>{ev.id}</td>
                <td>{ev.vehicle_id}</td>
                <td><span className="swatch" style={{ background: COLORS[ev.color] || "#555" }} />{ev.color}</td>
                <td>{ev.direction}</td>
                <td>{new Date(ev.crossed_at).toLocaleTimeString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}