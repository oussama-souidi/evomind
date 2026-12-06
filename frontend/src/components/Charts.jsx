import { useEffect, useId, useMemo, useRef, useState } from "react";
import { num } from "../lib/i18n.js";

function useWidth() {
  const ref = useRef(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.floor(e.contentRect.width)));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1;
  const raw = span / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

const SUPS = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const decade = (e) => `10${String(e).split("").map((c) => SUPS[+c] ?? "⁻").join("")}`;

function nearestIndex(points, x) {
  let lo = 0, hi = points.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (points[mid][0] < x) lo = mid; else hi = mid;
  }
  return Math.abs(points[lo][0] - x) <= Math.abs(points[hi][0] - x) ? lo : hi;
}

/**
 * series: [{ name, color, dash, points: [[x, y]], width }], sorted by x.
 * Many series (one per seed): hover picks the nearest line and dims the rest.
 */
export function LineChart({ series, height = 260, xLog = false, xLabel, yDomain, xFmt, yFmt = (v) => `${num(100 * v, 0)} %`,
  animate = true, legend = true, label }) {
  const [ref, W] = useWidth();
  const clip = useId().replace(/:/g, "");
  const [hover, setHover] = useState(null);
  const M = { t: 12, r: 16, b: 40, l: 48 };
  const iw = Math.max(W - M.l - M.r, 10), ih = height - M.t - M.b;
  const all = series.flatMap((s) => s.points);

  const scales = useMemo(() => {
    if (!all.length) return null;
    const tx = (v) => (xLog ? Math.log10(Math.max(v, 1e-12)) : v);
    let x0 = Math.min(...all.map((p) => tx(p[0]))), x1 = Math.max(...all.map((p) => tx(p[0])));
    if (x0 === x1) x1 = x0 + 1;
    let [y0, y1] = yDomain || [Math.min(...all.map((p) => p[1])), Math.max(...all.map((p) => p[1]))];
    if (!yDomain) { const pad = (y1 - y0) * 0.08 || 0.1; y0 = Math.max(0, y0 - pad); y1 += pad; }
    const xs = (v) => ((tx(v) - x0) / (x1 - x0)) * iw;
    const ys = (v) => ih - ((v - y0) / (y1 - y0)) * ih;
    const xt = xLog
      ? Array.from({ length: Math.floor(x1) - Math.ceil(x0) + 1 }, (_, i) => 10 ** (Math.ceil(x0) + i))
      : niceTicks(x0, x1, Math.max(2, Math.round(iw / 90)));
    return { xs, ys, xt, yt: niceTicks(y0, y1, 4), x0, x1, tx };
  }, [series, iw, ih, xLog, yDomain]); // eslint-disable-line react-hooks/exhaustive-deps

  const many = series.length > 4;
  const onMove = (e) => {
    if (!scales) return;
    const r = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - r.left - M.l, py = e.clientY - r.top - M.t;
    const dataX = (() => { const t = scales.x0 + (px / iw) * (scales.x1 - scales.x0); return xLog ? 10 ** t : t; })();
    const hits = series.map((s, si) => {
      if (!s.points.length) return null;
      const i = nearestIndex(s.points, dataX);
      const [x, y] = s.points[i];
      return { si, x, y, d: Math.abs(scales.ys(y) - py) + Math.abs(scales.xs(x) - px) * 0.3 };
    }).filter(Boolean);
    if (!hits.length) return;
    setHover({ px: Math.min(Math.max(px, 0), iw), hits: many ? [hits.reduce((a, b) => (b.d < a.d ? b : a))] : hits });
  };

  const fmtX = xFmt || ((v) => (xLog ? decade(Math.round(Math.log10(v))) : num(v, 0)));
  const names = [...new Map(series.map((s) => [s.name, s])).values()];
  const focus = hover && many ? hover.hits[0].si : null;

  return (
    <figure className="chart" ref={ref}>
      {legend && names.length > 1 && (
        <figcaption className="legend">
          {names.map((s) => (
            <span key={s.name}><svg width="22" height="8" aria-hidden="true"><line x1="0" y1="4" x2="22" y2="4" stroke={s.color} strokeWidth="2.5" strokeDasharray={s.dash} /></svg>{s.name}</span>
          ))}
        </figcaption>
      )}
      {W > 0 && scales && (
        <svg width={W} height={height} role="img" aria-label={label} onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
          <defs>
            <clipPath id={clip}><rect className={animate ? "reveal-x" : ""} x="0" y="-4" width={iw} height={ih + 8} /></clipPath>
          </defs>
          <g transform={`translate(${M.l},${M.t})`}>
            {scales.yt.map((v) => (
              <g key={v} className="tick">
                <line x1="0" x2={iw} y1={scales.ys(v)} y2={scales.ys(v)} />
                <text x="-10" y={scales.ys(v)} dy="0.32em" textAnchor="end">{yFmt(v)}</text>
              </g>
            ))}
            {scales.xt.map((v) => (
              <text key={v} className="tick" x={scales.xs(v)} y={ih + 22} textAnchor="middle">{fmtX(v)}</text>
            ))}
            <line className="axis" x1="0" x2={iw} y1={ih} y2={ih} />
            {xLabel && <text className="axis-label" x={iw} y={ih + 38} textAnchor="end">{xLabel}</text>}
            <g clipPath={`url(#${clip})`}>
              {series.map((s, si) => (
                <path key={si} d={s.points.map(([x, y], i) => `${i ? "L" : "M"}${scales.xs(x).toFixed(1)},${scales.ys(y).toFixed(1)}`).join("")}
                  fill="none" stroke={s.color} strokeWidth={s.width || 2} strokeDasharray={s.dash} strokeLinejoin="round" strokeLinecap="round"
                  opacity={focus == null ? (s.opacity ?? 1) : focus === si ? 1 : 0.15} style={{ transition: "opacity .2s" }} />
              ))}
            </g>
            {hover && (
              <g className="hover" pointerEvents="none">
                <line x1={hover.px} x2={hover.px} y1="0" y2={ih} />
                {hover.hits.map((h) => (
                  <circle key={h.si} cx={scales.xs(h.x)} cy={scales.ys(h.y)} r="4.5" fill="var(--bg)" stroke={series[h.si].color} strokeWidth="2.5" />
                ))}
              </g>
            )}
          </g>
        </svg>
      )}
      {hover && (
        <div className="tooltip" style={{ left: Math.min(M.l + hover.px + 14, W - 190), top: M.t + 8 + (legend && names.length > 1 ? 30 : 0) }}>
          <div className="tt-x">{xLabel?.split(" (")[0]} · {xLog ? num(hover.hits[0].x / 10 ** Math.floor(Math.log10(hover.hits[0].x)), 1) + " × " + decade(Math.floor(Math.log10(hover.hits[0].x))) : num(hover.hits[0].x, 0)}</div>
          {hover.hits.map((h) => (
            <div key={h.si} className="tt-row"><i style={{ background: series[h.si].color }} />{series[h.si].name}<b>{yFmtFine(yFmt, h.y)}</b></div>
          ))}
        </div>
      )}
    </figure>
  );
}

// Tooltips show one more decimal than axis ticks.
const yFmtFine = (fmt, v) => (fmt.fine ? fmt.fine(v) : fmt(v));

// Greedy word wrap into at most two lines of ~max characters.
function wrap(text, max) {
  const lines = [""];
  for (const w of text.split(" ")) {
    const cur = lines.at(-1);
    if (!cur || (cur + " " + w).length <= max || lines.length === 2) lines[lines.length - 1] = cur ? `${cur} ${w}` : w;
    else lines.push(w);
  }
  return lines.map((l) => (l.length > max + 4 ? l.slice(0, max + 3) + "…" : l));
}

/** bars: [{ label, value, err, color }], values in [0, 1]. */
export function BarChart({ bars, height = 280, label, fmt }) {
  const [ref, W] = useWidth();
  const M = { t: 30, r: 8, b: 54, l: 44 };
  const iw = Math.max(W - M.l - M.r, 10), ih = height - M.t - M.b;
  const ys = (v) => ih - v * ih;
  const bw = Math.min(88, (iw / bars.length) * 0.56);
  const slot = iw / bars.length;
  return (
    <figure className="chart" ref={ref}>
      {W > 0 && (
        <svg width={W} height={height} role="img" aria-label={label}>
          <g transform={`translate(${M.l},${M.t})`}>
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v} className="tick">
                <line x1="0" x2={iw} y1={ys(v)} y2={ys(v)} />
                <text x="-10" y={ys(v)} dy="0.32em" textAnchor="end">{num(100 * v, 0)} %</text>
              </g>
            ))}
            {bars.map((b, i) => {
              const cx = slot * i + slot / 2;
              return (
                <g key={b.label} className="bar" style={{ "--d": `${i * 90}ms` }}>
                  <rect className="grow-y" x={cx - bw / 2} y={ys(b.value)} width={bw} height={ih - ys(b.value)} fill={b.color} />
                  {b.err != null && (
                    <g className="fade-in" stroke="var(--ink)" strokeWidth="1.5">
                      <line x1={cx} x2={cx} y1={ys(Math.min(1, b.value + b.err))} y2={ys(Math.max(0, b.value - b.err))} />
                      <line x1={cx - 6} x2={cx + 6} y1={ys(Math.min(1, b.value + b.err))} y2={ys(Math.min(1, b.value + b.err))} />
                      <line x1={cx - 6} x2={cx + 6} y1={ys(Math.max(0, b.value - b.err))} y2={ys(Math.max(0, b.value - b.err))} />
                    </g>
                  )}
                  <text className="bar-value fade-in" x={cx} y={ys(Math.min(1, b.value + (b.err || 0))) - 10} textAnchor="middle">{fmt(b.value)}</text>
                  <text className="bar-label" x={cx} y={ih + 20} textAnchor="middle">
                    {wrap(b.label, Math.max(6, Math.floor(slot / 7))).map((line, k) => <tspan key={k} x={cx} dy={k ? "1.25em" : 0}>{line}</tspan>)}
                  </text>
                </g>
              );
            })}
            <line className="axis" x1="0" x2={iw} y1={ih} y2={ih} />
          </g>
        </svg>
      )}
    </figure>
  );
}
