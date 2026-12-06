import { useState } from "react";
import { useFetch } from "../lib/api.js";
import { CROSSOVER, LABELS, METHOD, download, num, pct, sci, secs, toCSV } from "../lib/i18n.js";
import { LineChart } from "../components/Charts.jsx";
import { Arrow, ErrorState, Loading, PageHead, Panel } from "../components/ui.jsx";

export default function Runs() {
  const { data, error, loading, reload } = useFetch("/api/runs");
  const [pick, setPick] = useState(null);
  const head = <PageHead index="Historique" title="Exécutions sauvegardées" lead="Toutes les expériences enregistrées depuis la page Expérience ou la ligne de commande." />;
  if (error) return <>{head}<ErrorState error={error} onRetry={reload} /></>;
  if (loading && !data) return <>{head}<Loading /></>;
  if (!data.length) {
    return (
      <>{head}
        <div className="idle card">
          <h3>Aucune exécution enregistrée.</h3>
          <p>Lancez-en une depuis la page Expérience en gardant « Enregistrer cette exécution » activé.</p>
          <a className="btn btn-primary" href="#/run">Lancer une expérience <Arrow /></a>
        </div>
      </>
    );
  }
  const current = data.find((r) => r.name === pick) || data[0];
  return (
    <>
      {head}
      <div className="runs-layout">
        <div className="table-wrap card runs-table">
          <table>
            <caption className="sr-only">Choisissez une exécution pour l'examiner</caption>
            <thead><tr><th>Exécution</th><th>Méthode</th><th className="n">Graine</th><th className="n">Test</th><th className="n">Validation</th><th className="n">Calcul</th><th className="n">Durée</th></tr></thead>
            <tbody>
              {data.map((r) => (
                <tr key={r.name} className={r.name === current.name ? "selected" : ""} onClick={() => setPick(r.name)}>
                  <td><button className="row-btn mono" onClick={() => setPick(r.name)} aria-pressed={r.name === current.name}>{stamp(r.name)}</button></td>
                  <td><i className="swatch" style={{ background: METHOD[r.method].color }} />{METHOD[r.method].short}</td>
                  <td className="n mono">{r.seed}</td>
                  <td className="n mono">{pct(r.test_acc)}</td>
                  <td className="n mono">{pct(r.val_acc)}</td>
                  <td className="n mono">{sci(r.total_compute)}</td>
                  <td className="n mono">{secs(r.time_s)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="row-end">
          <span className="muted">{data.length} exécutions</span>
          <button className="btn btn-ghost btn-sm" onClick={() => download("runs.csv", toCSV(data.map(({ config, ...r }) => ({ ...r, ...config }))))}>Télécharger toutes les exécutions (CSV)</button>
        </div>
        <Inspector run={current} />
      </div>
    </>
  );
}

// ga_20261120-155508-406193_seed0 -> "20/11/2026 15:55:08"
function stamp(name) {
  const m = /_(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})/.exec(name);
  return m ? `${m[3]}/${m[2]}/${m[1]} ${m[4]}:${m[5]}:${m[6]}` : name;
}

function Inspector({ run }) {
  const { data, error } = useFetch(`/api/runs/${run.name}`);
  const xTitle = run.method === "backprop" ? "époque" : "génération";
  const lossFmt = (v) => num(v, 1); lossFmt.fine = (v) => num(v, 3);
  const accFmt = (v) => `${num(100 * v, 0)} %`; accFmt.fine = pct;
  return (
    <section className="inspector" key={run.name}>
      <div className="inspector-head">
        <p className="eyebrow"><i className="swatch" style={{ background: METHOD[run.method].color }} />{METHOD[run.method].label} · {stamp(run.name)}</p>
        <h2 className="mono">{pct(run.test_acc)} <small>en test</small></h2>
        <ul className="chips">
          {Object.entries(run.config).map(([k, v]) => (
            <li key={k}><span>{LABELS[k] || k}</span><b className="mono">{CROSSOVER[v] || (typeof v === "number" ? String(v).replace(".", ",") : v)}</b></li>
          ))}
        </ul>
      </div>
      {error && <ErrorState error={error} />}
      {data && (
        <div className="chart-pair">
          <Panel title="Erreur d'entraînement" note="Plus bas : mieux.">
            <LineChart series={[{ name: "Meilleur réseau", color: METHOD[run.method].color, points: data.map((r) => [r.step, r.train_loss]) },
              ...(data[0]?.mean_loss != null ? [{ name: "Moyenne de la population", color: "var(--c-rs)", dash: "4 3", points: data.map((r) => [r.step, r.mean_loss]) }] : [])]}
              xLabel={xTitle} yFmt={lossFmt} label="Erreur d'entraînement" />
          </Panel>
          <Panel title="Précision de validation" note="Plus haut : mieux.">
            <LineChart series={[{ name: "Validation", color: METHOD[run.method].color, points: data.map((r) => [r.step, r.val_acc]) }]} xLabel={xTitle}
              yDomain={[0, 1]} yFmt={accFmt} legend={false} label="Précision de validation" />
          </Panel>
        </div>
      )}
    </section>
  );
}
