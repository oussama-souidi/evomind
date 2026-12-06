import { useEffect, useRef, useState } from "react";
import { invalidate, train, useFetch } from "../lib/api.js";
import { BASIC, BOUNDS, CROSSOVER, HELP, LABELS, METHOD, METHODS, VARIANT_METHOD, num, pct, sci, secs } from "../lib/i18n.js";
import { LineChart } from "../components/Charts.jsx";
import { PredictionGrid } from "../components/Digits.jsx";
import { StudyCurves } from "../components/Study.jsx";
import { Arrow, CountUp, Fig, Values } from "../components/ui.jsx";

let kept = null; // last finished run, kept while the tab lives (like a session)
const log = []; // every finished run of this visit, newest last
const newSeed = () => Math.floor(Math.random() * 10000);
const clock = (d) => d.toLocaleTimeString("fr-FR");
const STEP = { crossover_prob: 0.05, mutation_rate: 0.01, sigma_start: 0.01, sigma_end: 0.005, lr: 0.0005 };

// On narrow screens the results sit below the form: bring them into view when they change.
const reveal = () => requestAnimationFrame(() => {
  const el = document.querySelector(".stage");
  const top = el?.getBoundingClientRect().top ?? 0;
  if (top < 0 || top > innerHeight * 0.6) el.scrollIntoView({ behavior: "smooth", block: "start" });
});

export default function Run({ meta }) {
  const [method, setMethod] = useState("ga");
  const [values, setValues] = useState(() => defaults(meta, "ga"));
  const [save, setSave] = useState(true);
  const [live, setLive] = useState(null); // { rows, total, method }
  const [result, setResult] = useState(kept);
  const [error, setError] = useState(null);
  const abort = useRef(null);
  useEffect(() => () => abort.current?.abort(), []);

  const pick = (m) => { setMethod(m); setValues(defaults(meta, m)); setError(null); };
  const fieldsOf = meta.methods[method];

  async function start(e) {
    e.preventDefault();
    setError(null);
    const ctrl = new AbortController();
    abort.current = ctrl;
    const rows = [];
    const config = { ...values }, at = new Date();
    setLive({ rows: [], total: 0, method });
    reveal();
    try {
      await train({ method, config: values, save }, (ev, d) => {
        if (ev === "progress") { rows.push(d); setLive((l) => ({ ...l, rows: [...rows], total: d.total })); }
        if (ev === "error") setError(d.error);
        if (ev === "done") {
          const prev = log.at(-1);
          kept = { ...d, config, at, n: log.length + 1, prev, same: prev && prev.method === method && JSON.stringify(prev.config) === JSON.stringify(config) };
          log.push(kept); setResult(kept); reveal(); if (d.out) invalidate("/api/runs");
        }
      }, ctrl.signal);
    } catch (err) {
      if (err.name !== "AbortError") setError(err.message);
    } finally {
      setLive(null);
      abort.current = null;
    }
  }

  return (
    <div className="run-layout">
      <form className="console" onSubmit={start}>
        <div>
          <p className="kicker">Expérience</p>
          <h1>Entraîner le réseau</h1>
        </div>
        <fieldset className="methods" disabled={!!live}>
          <legend className="label">Méthode</legend>
          {METHODS.map((m) => (
            <label key={m} className={`method ${method === m ? "on" : ""}`} style={{ "--c": METHOD[m].color }}>
              <input type="radio" name="method" value={m} checked={method === m} onChange={() => pick(m)} />
              <span className="method-name">{METHOD[m].label}</span>
              <span className="method-desc">{METHOD[m].plain}</span>
            </label>
          ))}
        </fieldset>

        <fieldset className="fields" disabled={!!live}>
          <legend className="label">Paramètres</legend>
          {fieldsOf.filter((f) => BASIC[method].includes(f.name)).map((f) => (
            <Field key={f.name} f={f} value={values[f.name]} onChange={(v) => setValues({ ...values, [f.name]: v })} />
          ))}
          <details className="advanced">
            <summary>Paramètres avancés <span className="mono">{fieldsOf.length - BASIC[method].length}</span></summary>
            <div className="advanced-body">
              {fieldsOf.filter((f) => !BASIC[method].includes(f.name)).map((f) => (
                <Field key={f.name} f={f} value={values[f.name]} onChange={(v) => setValues({ ...values, [f.name]: v })} />
              ))}
            </div>
          </details>
          <label className="switch">
            <input type="checkbox" checked={save} onChange={(e) => setSave(e.target.checked)} />
            <span className="switch-track" aria-hidden="true"><span /></span>
            <span>Enregistrer cette exécution <small>dans results/runs, visible dans l'historique</small></span>
          </label>
        </fieldset>

        {live ? (
          // Separate keys: if React reused this <button> it could turn back into "submit" mid-click and relaunch the run.
          <button key="stop" type="button" className="btn btn-ghost btn-block" onClick={(e) => { e.preventDefault(); abort.current?.abort(); }}>Arrêter l'entraînement</button>
        ) : (
          <button key="go" type="submit" className="btn btn-primary btn-block">Lancer l'entraînement <Arrow /></button>
        )}
        <p className="hint">Environ 1 s pour la rétropropagation et 5 s pour l'algorithme génétique avec les réglages par défaut. Quitter la page arrête l'entraînement.</p>
      </form>

      <div className="stage" aria-live="polite">
        {error && <div className="alert" role="alert"><b>Ces paramètres ne peuvent pas être lancés.</b> {error}</div>}
        {live ? <LiveView live={live} /> : result ? <ResultView r={result} /> : <Idle />}
      </div>
    </div>
  );
}

// A fresh random seed each time a method is picked, so successive runs differ unless the user fixes the seed.
function defaults(meta, m) {
  return { ...Object.fromEntries(meta.methods[m].map((f) => [f.name, f.default])), seed: newSeed() };
}

function Field({ f, value, onChange }) {
  const reroll = f.name === "seed" && <button type="button" className="reroll" onClick={() => onChange(newSeed())}>autre graine</button>;
  const [help, setHelp] = useState(false);
  const id = `f-${f.name}`;
  const [lo, hi] = BOUNDS[f.name] || [];
  const isInt = f.type === "int";
  const step = isInt ? 1 : STEP[f.name] || 0.01;
  const clamp = (v) => Math.min(hi, Math.max(lo, v));
  const nudge = (d) => onChange(+clamp((Number(value) || 0) + d * step).toFixed(isInt ? 0 : 4));
  return (
    <div className="field-row">
      <div className="field-label">
        <label htmlFor={id}>{LABELS[f.name] || f.name}</label>
        {reroll}
        {HELP[f.name] && (
          <button type="button" className="help-btn" aria-expanded={help} aria-controls={`${id}-help`} aria-label={`Aide : ${LABELS[f.name]}`} onClick={() => setHelp(!help)}>?</button>
        )}
      </div>
      {help && <p id={`${id}-help`} className="field-help">{HELP[f.name]}</p>}
      {f.name === "crossover" ? (
        <div className="seg" role="radiogroup" aria-label={LABELS.crossover}>
          {Object.entries(CROSSOVER).map(([k, l]) => (
            <button type="button" role="radio" aria-checked={value === k} key={k} className={value === k ? "on" : ""} onClick={() => onChange(k)}>{l}</button>
          ))}
        </div>
      ) : (
        <div className="stepper">
          <button type="button" aria-label="Diminuer" onClick={() => nudge(-1)} disabled={value <= lo}>−</button>
          <input id={id} type="number" inputMode={isInt ? "numeric" : "decimal"} min={lo} max={hi} step={isInt ? 1 : "any"} required
            value={value} onChange={(e) => onChange(e.target.value === "" ? "" : Number(e.target.value))} />
          <button type="button" aria-label="Augmenter" onClick={() => nudge(1)} disabled={value >= hi}>+</button>
        </div>
      )}
    </div>
  );
}

const accFmt = (v) => `${num(100 * v, 0)} %`; accFmt.fine = (v) => pct(v);
const lossFmt = (v) => num(v, 1); lossFmt.fine = (v) => num(v, 3);

// Curves shrink on short screens so the whole result stays on one screen.
const figH = () => Math.round(Math.max(140, Math.min(200, innerHeight - 640)));

function Figures({ rows, method, animate, height = figH() }) {
  const xTitle = method === "backprop" ? "époque" : "génération";
  const c = METHOD[method].color;
  const loss = [{ name: "Meilleur réseau", color: c, points: rows.map((r) => [r.step, r.train_loss]) }];
  if (rows[0]?.mean_loss != null) loss.push({ name: "Moyenne de la population", color: "var(--c-rs)", dash: "4 3", points: rows.map((r) => [r.step, r.mean_loss]) });
  return (
    <div className="fig-pair">
      <Fig n={1} title="Précision de validation" cap="Mesurée sur 360 chiffres jamais vus à l'entraînement. Plus haut : mieux.">
        <LineChart series={[{ name: "Validation", color: c, points: rows.map((r) => [r.step, r.val_acc]) }]} xLabel={xTitle} yDomain={[0, 1]} yFmt={accFmt} legend={false} animate={animate} height={height} label="Précision de validation" />
      </Fig>
      <Fig n={2} title="Erreur d'entraînement" cap="Entropie croisée sur les 1 077 chiffres d'entraînement. Plus bas : mieux.">
        <LineChart series={loss} xLabel={xTitle} yFmt={lossFmt} animate={animate} height={height} label="Erreur d'entraînement" />
      </Fig>
    </div>
  );
}

function Idle() {
  const compare = useFetch("/api/studies/compare");
  return (
    <>
      <div className="headline" style={{ "--c": "var(--ink)" }}>
        <p style={{ maxWidth: "none" }}>Choisissez une méthode et lancez l'entraînement : la progression et les courbes s'affichent en direct ici, puis le réseau lit 30 chiffres qu'il n'a jamais vus.</p>
      </div>
      {compare.data?.runs.length > 0 && (
        <StudyCurves study={compare.data} color={(v) => METHOD[VARIANT_METHOD[v]]?.color} dash={(v) => METHOD[VARIANT_METHOD[v]]?.dash} n={1} height={380}
          cap={<><b>Pour comparer : les 15 exécutions de référence</b> (réglages par défaut, 5 graines par méthode). Noir : rétropropagation ; rouge : algorithme génétique ; gris : hasard.</>} />
      )}
    </>
  );
}

function LiveView({ live }) {
  const last = live.rows.at(-1);
  const xTitle = live.method === "backprop" ? "époque" : "génération";
  const k = last && live.total ? last.step / live.total : 0;
  return (
    <>
      <div className="row-end">
        <h2 style={{ fontSize: 26 }}><span className="live-dot" aria-hidden="true" />Entraînement · {METHOD[live.method].label}</h2>
        <span className="muted num">{xTitle} {last?.step ?? 0} / {live.total || "…"}</span>
      </div>
      <div className="progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow={Math.round(100 * k)}><i style={{ transform: `scaleX(${k})` }} /></div>
      <dl className="stats">
        <div><dt>Validation</dt><dd>{last ? pct(last.val_acc) : "–"}</dd></div>
        <div><dt>Erreur</dt><dd>{last ? num(last.train_loss, 3) : "–"}</dd></div>
        <div><dt>Calcul</dt><dd>{last ? sci(last.compute) : "–"}</dd></div>
        <div><dt>Temps</dt><dd>{last ? secs(last.time) : "–"}</dd></div>
      </dl>
      {live.rows.length > 1 && <Figures rows={live.rows} method={live.method} animate={false} />}
    </>
  );
}

function ResultView({ r }) {
  const f = r.final;
  const p = r.predictions;
  const right = p.pred.filter((v, i) => v === p.truth[i]).length;
  const xTitle = r.method === "backprop" ? "époque" : "génération";
  return (
    <>
      <div className="headline" style={{ "--c": METHOD[r.method].color }}>
        <span className="big-num"><CountUp value={Math.round(100 * f.test_acc)} format={(v) => Math.round(v)} /> / 100</span>
        <p>chiffres inédits lus correctement · {METHOD[r.method].label}, graine {r.seed}.</p>
      </div>
      {r.at && (
        <p className="run-log">
          <b>Exécution n° {r.n}</b>, lancée à {clock(r.at)} : {r.final.steps} {r.method === "backprop" ? "époques" : "générations"} calculées
          en {secs(r.final.time_s)} sur le serveur.
          {r.prev && <> Précédente : {pct(r.prev.final.test_acc)} ({METHOD[r.prev.method].label}, graine {r.prev.seed}).</>}
          {r.same && <> <b>Mêmes réglages et même graine que la précédente : le résultat est identique, c'est voulu.</b> Le calcul est
            reproductible ; changez la graine pour obtenir une autre évolution.</>}
        </p>
      )}
      <dl className="stats">
        <div><dt>Précision test</dt><dd>{pct(f.test_acc)}</dd></div>
        <div><dt>Validation</dt><dd>{pct(f.val_acc)}</dd></div>
        <div><dt>Durée</dt><dd>{secs(f.time_s)}</dd></div>
        <div><dt>Calcul</dt><dd>{sci(f.total_compute)}</dd></div>
      </dl>
      <Figures rows={r.history} method={r.method} animate />
      <Fig n={3} title={`Réponses sur 30 chiffres de test · ${right} justes`} aside={<span className="fig-cap" style={{ color: "var(--c-ga)" }}>encadré rouge : erreur</span>}>
        <PredictionGrid images={p.images} pred={p.pred} truth={p.truth} wide />
      </Fig>
      <div className="row-end">
        <Values columns={[{ key: "step", label: xTitle }, { key: "train_loss", label: "erreur", num: true, fmt: (v) => num(v, 3) },
          { key: "val_acc", label: "précision validation", num: true, fmt: pct }, { key: "compute", label: "calcul", num: true, fmt: sci }]} rows={r.history} />
        <span className="result-foot">{r.out ? `enregistré dans ${r.out}` : "non enregistré"}</span>
      </div>
    </>
  );
}
