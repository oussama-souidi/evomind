/** One 8×8 digit from raw 0–16 pixels, drawn as square cells of light. */
export function Digit({ pixels, size = 56, className = "", title }) {
  return (
    <svg className={`digit ${className}`} width={size} height={size} viewBox="0 0 8 8" role="img" aria-label={title}>
      {pixels.map((v, i) => (
        <rect key={i} x={(i % 8) + 0.05} y={Math.floor(i / 8) + 0.05} width="0.9" height="0.9"
          fill="currentColor" opacity={0.05 + (v / 16) * 0.95} />
      ))}
    </svg>
  );
}

/** Grid of test digits; a wrong reading is overexposed and carries the true label. */
export function PredictionGrid({ images, pred, truth, wide = false }) {
  return (
    <ol className={`pred-grid ${wide ? "wide" : ""}`}>
      {images.map((img, i) => {
        const ok = pred[i] === truth[i];
        return (
          <li key={i} className={ok ? "ok" : "bad"} style={{ "--i": i }}>
            <Digit pixels={img} size={52} title={`Image ${i + 1}, lu ${pred[i]}${ok ? "" : `, vrai ${truth[i]}`}`} />
            <span className="pred-label">{pred[i]}{!ok && <small>vrai {truth[i]}</small>}</span>
          </li>
        );
      })}
    </ol>
  );
}
