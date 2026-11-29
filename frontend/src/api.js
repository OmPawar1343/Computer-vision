// Thin API client — all calls go through the Vite proxy (/api -> :8000).

export async function fetchStats() {
  const r = await fetch("/api/stats");
  if (!r.ok) throw new Error(`stats ${r.status}`);
  return r.json();
}

export async function fetchEvents(limit = 50) {
  const r = await fetch(`/api/events?limit=${limit}`);
  if (!r.ok) throw new Error(`events ${r.status}`);
  return r.json();
}

export async function fetchHourly(hours = 24) {
  const r = await fetch(`/api/hourly?hours=${hours}`);
  if (!r.ok) throw new Error(`hourly ${r.status}`);
  return r.json();
}

export async function fetchStreamInfo() {
  const r = await fetch("/api/stream");
  if (!r.ok) throw new Error(`stream ${r.status}`);
  return r.json();
}

export async function fetchVideos() {
  const r = await fetch("/api/videos");
  if (!r.ok) throw new Error(`videos ${r.status}`);
  return r.json();
}

export async function publishVideo(file, countLine = null) {
  const r = await fetch("/api/publish", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ file, count_line: countLine }),
  });
  return r.json();
}

export async function unpublish() {
  const r = await fetch("/api/unpublish", { method: "POST" });
  return r.json();
}
