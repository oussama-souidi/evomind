import { useState } from "react";
import { getJSON } from "../lib/api.js";
import { download, num, pct, sci, secs, toCSV, variantLabel } from "../lib/i18n.js";
import { BarChart, LineChart } from "./Charts.jsx";
import { Fig, Values } from "./ui.jsx";

const accFmt = (v) => `${num(100 * v, 0)} %`;
accFmt.fine = (v) => pct(v);

/** One line per run: validation accuracy against compute (log axis). */
export function curvesOf(study, color, dash) {
  const order = study.variants;
  return study.runs.map((r) => {
    const i = order.indexOf(r.variant);
    return { name: variantLabel(r.variant), color: color(r.variant, i), dash: dash(r.variant, i), width: 1.5,
      points: r.curve.filter(([, c]) => c > 0).map(([, c, a]) => [c, a]) };
  });
}

/** Incomplete study: say how much is saved and offer to run it. Returns null when complete. */
export function MissingStudy({ study, onDone }) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const have = study.runs.length;
  if (have >= study.expected) return null;
  const go = async () => {
    setBusy(true); setErr(null);
    try { await getJSON(`/api/studies/${study.name}/run`, { method: "POST" }); onDone(); } catch (e) { setErr(e.message); } finally { setBusy(false); }
  };
  return (
    <div className="missing">
      <div>
        <b>{have} exécutions sur {study.expected} enregistrées.</b>
        <p>Lancez l'étude pour compléter cette page, ou depuis un terminal : <code>docker compose run --rm app python -m src.study {study.name}</code></p>
        {err && <p className="alert" role="alert">{err}</p>}
      </div>
      <button className="btn btn-primary" onClick={go} disabled={busy}>
        {busy ? <><span className="spinner" aria-hidden="true" /> 5 graines par variante, une à deux minutes…</> : "Lancer cette étude"}
      </button>
    </div>
  );
}

export function StudyCurves({ study, color, dash, n, height = 330, cap }) {
  return (
    <Fig n={n} title="Précision de validation selon le calcul" cap={cap || <><b>Une ligne par exécution (5 graines).</b> L'axe horizontal, en images traitées, est logarithmique : plus à gauche, même précision pour moins de calcul. Survolez une ligne pour l'isoler.</>}>
      <LineChart series={curvesOf(study, color, dash)} xLog xLabel="calcul (images traitées)" yDomain={[0, 1]} yFmt={accFmt} height={height} label="Précision de validation selon le calcul, une ligne par exécution" />
    </Fig>
  );
}

export function StudyBars({ study, color, n, height = 300 }) {
  const order = study.variants.filter((v) => study.summary.some((s) => s.variant === v));
  const bars = order.map((v, i) => {
    const s = study.summary.find((x) => x.variant === v);
    return { label: variantLabel(v), value: s.test_acc, err: s.test_std, color: color(v, i) };
  });
  return (
    <Fig n={n} title="Précision en test" cap={<><b>Moyenne de 5 exécutions.</b> La moustache montre l'écart-type entre graines.</>}>
      <BarChart bars={bars} fmt={(v) => pct(v)} height={height} label="Précision en test par variante" />
    </Fig>
  );
}

export function SummaryTable({ study, color }) {
  const order = study.variants.filter((v) => study.summary.some((s) => s.variant === v));
  const best = Math.max(...study.summary.map((s) => s.test_acc));
  return (
    <div className="table-wrap">
      <table className="summary">
        <thead><tr><th>Variante</th><th className="n">Précision test</th><th className="n">Écart-type</th><th className="n">Validation</th><th className="n">Calcul</th><th className="n">Durée</th><th className="n">Exécutions</th></tr></thead>
        <tbody>
          {order.map((v, i) => {
            const s = study.summary.find((x) => x.variant === v);
            return (
              <tr key={v} className={s.test_acc === best ? "best" : ""}>
                <td><i className="swatch" style={{ background: color(v, i) }} />{variantLabel(v)}</td>
                <td className="n"><span className="cell-bar" style={{ "--w": s.test_acc }} />{pct(s.test_acc)}</td>
                <td className="n">{pct(s.test_std)}</td>
                <td className="n">{pct(s.val_acc)}</td>
                <td className="n">{sci(s.compute)}</td>
                <td className="n">{secs(s.time_s)}</td>
                <td className="n">{s.seeds}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function StudyDownload({ study }) {
  const rows = study.runs.map(({ curve, ...r }) => r); // eslint-disable-line no-unused-vars
  return (
    <div className="row-end">
      <Values summary="Afficher chaque exécution" columns={[{ key: "variant", label: "variante", fmt: variantLabel }, { key: "seed", label: "graine", num: true },
        { key: "test_acc", label: "précision test", num: true, fmt: pct }, { key: "val_acc", label: "validation", num: true, fmt: pct },
        { key: "total_compute", label: "calcul", num: true, fmt: sci }, { key: "time_s", label: "durée", num: true, fmt: secs }]} rows={rows} />
      <button className="btn btn-ghost btn-sm" onClick={() => download(`${study.name}_runs.csv`, toCSV(rows))}>Télécharger les exécutions (CSV)</button>
    </div>
  );
}
