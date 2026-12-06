import { useEffect, useState } from "react";

export async function getJSON(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

const cache = new Map();

/** Fetch once per url and keep the result for the session; `reload` refetches. */
export function useFetch(url) {
  const [state, set] = useState(() => (cache.has(url) ? { data: cache.get(url) } : { loading: true }));
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!url) return;
    if (cache.has(url) && tick === 0) return set({ data: cache.get(url) });
    let live = true;
    set((s) => ({ ...s, loading: true }));
    getJSON(url)
      .then((d) => { cache.set(url, d); live && set({ data: d }); })
      .catch((e) => live && set({ error: e.message }));
    return () => { live = false; };
  }, [url, tick]);
  return { ...state, reload: () => { cache.delete(url); setTick((t) => t + 1); } };
}

export const invalidate = (url) => cache.delete(url);

/** POST /api/train and read the server-sent events from the response body. */
export async function train(body, onEvent, signal) {
  const res = await fetch("/api/train", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
  });
  if (!res.ok) {
    const d = await res.json().catch(() => ({}));
    throw new Error(d.error || `HTTP ${res.status}`);
  }
  const reader = res.body.getReader();
  // Aborting the fetch alone doesn't stop an already-streaming body in Chromium: cancel the reader too.
  // That closes the connection, and the server stops the run when its next write fails.
  signal?.addEventListener("abort", () => reader.cancel().catch(() => {}), { once: true });
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, i);
      buf = buf.slice(i + 2);
      const ev = /^event: (.*)$/m.exec(chunk)?.[1];
      const data = /^data: (.*)$/m.exec(chunk)?.[1];
      if (ev && data) onEvent(ev, JSON.parse(data));
    }
  }
}
