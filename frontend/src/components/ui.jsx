import { useEffect, useRef, useState } from "react";

const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Adds `.inview` once the element is on screen; CSS keeps its animations paused until then. */
export function useInView() {
  const ref = useRef(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el || seen) return;
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { setSeen(true); io.disconnect(); } }, { threshold: 0.2 });
    io.observe(el);
    return () => io.disconnect();
  }, [seen]);
  return [ref, seen];
}

export function InView({ as: Tag = "div", className = "", children, ...rest }) {
  const [ref, seen] = useInView();
  return <Tag ref={ref} data-io className={`${className} ${seen ? "inview" : ""}`} {...rest}>{children}</Tag>;
}

/** Counts from 0 to `value` once it scrolls into view (or instantly under reduced motion). */
export function CountUp({ value, format, duration = 1100 }) {
  const [ref, seen] = useInView();
  const [v, setV] = useState(still() ? value : 0);
  const from = useRef(0);
  useEffect(() => {
    if (still()) return setV(value);
    if (!seen) return;
    let raf, t0;
    const start = from.current;
    const tick = (t) => {
      t0 ??= t;
      const k = Math.min(1, (t - t0) / duration);
      setV(start + (value - start) * (1 - (1 - k) ** 4));
      if (k < 1) raf = requestAnimationFrame(tick); else from.current = value;
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value, duration, seen]);
  return <span ref={ref} className="mono num">{format(v)}</span>;
}

export function PageHead({ index, title, lead, children }) {
  return (
    <header className="page-head">
      <div>
        <p className="kicker">{index}</p>
        <h1>{title}</h1>
        {lead && <p className="lead">{lead}</p>}
      </div>
      {children}
    </header>
  );
}

export function SectionHead({ index, title, lead }) {
  return (
    <div className="section-head">
      <p className="eyebrow">{index}</p>
      <h2>{title}</h2>
      {lead && <p className="lead">{lead}</p>}
    </div>
  );
}

export function Stat({ label, value, format, sub, color, children }) {
  return (
    <InView className="stat card">
      <div className="stat-label">{color && <i className="swatch" style={{ background: color }} />}{label}</div>
      <div className="stat-value">{format ? <CountUp value={value} format={format} /> : <span className="mono num">{value}</span>}</div>
      {sub && <div className="stat-sub">{sub}</div>}
      {children}
    </InView>
  );
}

/** Table alternative for a chart (screen readers, exact values). */
export function Values({ columns, rows, summary = "Afficher les valeurs" }) {
  return (
    <details className="values">
      <summary>{summary}</summary>
      <div className="table-wrap">
        <table>
          <thead><tr>{columns.map((c) => <th key={c.key} className={c.num ? "n" : ""}>{c.label}</th>)}</tr></thead>
          <tbody>{rows.map((r, i) => <tr key={i}>{columns.map((c) => <td key={c.key} className={c.num ? "n" : ""}>{c.fmt ? c.fmt(r[c.key], r) : r[c.key]}</td>)}</tr>)}</tbody>
        </table>
      </div>
    </details>
  );
}

export function Panel({ title, note, children, className = "" }) {
  return (
    <InView as="section" className={`panel card ${className}`}>
      {title && <h3 className="panel-title">{title}</h3>}
      {children}
      {note && <p className="panel-note">{note}</p>}
    </InView>
  );
}

export function Loading({ label = "Chargement" }) {
  return <div className="state"><span className="spinner" aria-hidden="true" />{label}…</div>;
}

export function ErrorState({ error, onRetry }) {
  return (
    <div className="state state-error" role="alert">
      <b>Impossible de charger ces données.</b> <span>{error}</span>
      {onRetry && <button className="btn btn-ghost btn-sm" onClick={onRetry}>Réessayer</button>}
    </div>
  );
}

export const Arrow = () => (
  <svg className="arrow" width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8h10M9 4l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" /></svg>
);

/** A numbered figure, as in a paper: rule, title, content, caption. */
export function Fig({ n, title, cap, children, className = "", aside }) {
  return (
    <InView as="figure" className={`fig ${className}`} style={{ margin: 0 }}>
      <div className="row-end"><span className="fig-title">{n != null && <b>Figure {n} — </b>}{title}</span>{aside}</div>
      {children}
      {cap && <figcaption className="fig-cap">{cap}</figcaption>}
    </InView>
  );
}
