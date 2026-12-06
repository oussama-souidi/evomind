import { useState } from "react";
import { useFetch } from "../lib/api.js";
import { METHOD, VARIANT_METHOD, int, pct } from "../lib/i18n.js";
import { Digit } from "../components/Digits.jsx";
import { StudyCurves } from "../components/Study.jsx";
import { Arrow, CountUp, Fig, SectionHead } from "../components/ui.jsx";

const color = (v) => METHOD[VARIANT_METHOD[v]]?.color;
const dash = (v) => METHOD[VARIANT_METHOD[v]]?.dash;
const bigPct = (v) => <>{(100 * v).toFixed(1).replace(".", ",")}<small>%</small></>;

export default function Overview({ meta }) {
  const compare = useFetch("/api/studies/compare");
  const study = compare.data;
  const s = Object.fromEntries((study?.summary || []).map((r) => [VARIANT_METHOD[r.variant], r]));
  const complete = s.ga && s.backprop && s.random;
  const ratio = complete ? Math.round(s.ga.compute / s.backprop.compute) : null;

  return (
    <>
      <section className="home">
        <div>
          <p className="kicker">Projet de techniques de calcul intelligent</p>
          <h1>Un réseau de neurones peut-il apprendre <em>sans gradient</em>&nbsp;?</h1>
          <p className="lead">
            Nous entraînons le même petit réseau ({int(meta.n_params)} poids) à lire des chiffres manuscrits de trois
            manières : par <b>rétropropagation</b>, par un <b>algorithme génétique</b> écrit de zéro, et par
            <b> recherche aléatoire</b>. Mêmes données, même réseau, même mesure du calcul.
          </p>
          <div className="actions">
            <a className="btn btn-primary" href="#/run">Lancer une expérience <Arrow /></a>
            <a className="btn btn-ghost" href="#/inside">Voir l'intérieur du réseau</a>
          </div>
          {complete && (
            <div className="results">
              <div><div className="big-num"><CountUp value={s.backprop.test_acc} format={bigPct} /></div><p><b>Rétropropagation</b><br />la plus précise</p></div>
              <div><div className="big-num" style={{ color: "var(--c-ga)" }}><CountUp value={s.ga.test_acc} format={bigPct} /></div><p><b>Algorithme génétique</b><br />sans gradient, {ratio}× plus de calcul</p></div>
              <div><div className="big-num" style={{ color: "var(--c-rs)" }}><CountUp value={s.random.test_acc} format={bigPct} /></div><p><b>Recherche aléatoire</b><br />même budget que l'algorithme génétique</p></div>
            </div>
          )}
        </div>
        <div className="stack" style={{ gap: 22 }}>
          {study?.runs.length > 0 ? (
            <StudyCurves study={study} color={color} dash={dash} n={1} height={300}
              cap={<><b>5 exécutions par méthode.</b> En noir la rétropropagation, en rouge l'algorithme génétique, en gris pointillé le hasard. L'axe horizontal (images traitées) est logarithmique : l'algorithme génétique atteint presque la même précision, mais avec {ratio ? `${ratio}×` : "bien"} plus de calcul.</>} />
          ) : (
            <div className="state">{compare.error ? "Comparaison indisponible." : <><span className="spinner" aria-hidden="true" />Chargement…</>}</div>
          )}
          <Fig n={2} title="Les données : chiffres manuscrits 8 × 8 (scikit-learn)"
            cap={`1 797 images, réparties ${meta.split.train} entraînement / ${meta.split.val} validation / ${meta.split.test} test.`}>
            <div className="samples">
              {meta.samples.images.slice(0, 10).map((img, i) => (
                <figure key={i}><Digit pixels={img} size={44} title={`Chiffre ${meta.samples.labels[i]}`} /><figcaption>{meta.samples.labels[i]}</figcaption></figure>
              ))}
            </div>
          </Fig>
        </div>
      </section>

      <ol className="how" aria-label="Les étapes de l'algorithme génétique">
        {STEPS.map(([t, d], i) => <li key={t}><h3><span>{i + 1}.</span>{t}</h3>{d}</li>)}
      </ol>

      <section className="section">
        <SectionHead index="Le réseau" title="64 pixels, 16 neurones, 10 chiffres." />
        <div className="data-grid">
          <Fig n={3} title="L'architecture" cap="Survolez ou sélectionnez un neurone caché : ses poids entrants et sortants forment le bloc que le croisement par neurone transmet d'un seul tenant.">
            <Network />
          </Fig>
          <div className="stack" style={{ gap: 22, alignContent: "start" }}>
            <Fig n={4} title="Répartition stratifiée">
              <div className="split" role="img" aria-label={`Entraînement ${meta.split.train}, validation ${meta.split.val}, test ${meta.split.test}`}>
                {[["Entraînement", meta.split.train], ["Validation", meta.split.val], ["Test", meta.split.test]].map(([k, n]) => (
                  <div key={k} style={{ flex: n }}><span>{int(n)}</span><small>{k}</small></div>
                ))}
              </div>
            </Fig>
            <Fig n={5} title="Les 20 premiers chiffres du jeu de test">
              <div className="samples">
                {meta.samples.images.map((img, i) => (
                  <figure key={i}><Digit pixels={img} size={40} title={`Chiffre ${meta.samples.labels[i]}`} /><figcaption>{meta.samples.labels[i]}</figcaption></figure>
                ))}
              </div>
            </Fig>
          </div>
        </div>
      </section>
    </>
  );
}

const STEPS = [
  ["Population", "100 réseaux tirés au hasard, chacun un vecteur de 1 210 poids."],
  ["Évaluation", "l'erreur de chacun sur les 1 077 chiffres d'entraînement."],
  ["Croisement", "deux parents choisis par tournoi ; l'enfant hérite de chaque neurone entier."],
  ["Mutation", "un bruit gaussien sur 5 % des poids ; les 2 meilleurs passent tels quels."],
];

// ---------- network diagram 64 → 16 → 10
function Network() {
  const [hot, setHot] = useState(null);
  const W = 560, H = 300, gx = 24, gy = 70, cell = 20;
  const hx = 300, ox = 500;
  const hy = (j) => 24 + j * ((H - 48) / 15);
  const oy = (k) => 40 + k * ((H - 80) / 9);
  const inputs = Array.from({ length: 64 }, (_, i) => [gx + (i % 8) * cell + cell / 2, gy + Math.floor(i / 8) * cell + cell / 2]);
  return (
    <svg className="net" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Réseau : 64 pixels d'entrée, 16 neurones cachés, 10 sorties">
      <g className="net-lines">
        {Array.from({ length: 16 }, (_, j) => (
          <g key={j} className={hot === j ? "on" : hot != null ? "off" : ""}>
            {inputs.filter((_, i) => (i + j) % 5 === 0).map(([x, y], i) => <line key={`i${i}`} x1={x} y1={y} x2={hx} y2={hy(j)} />)}
            {Array.from({ length: 10 }, (_, k) => <line key={`o${k}`} x1={hx} y1={hy(j)} x2={ox} y2={oy(k)} />)}
          </g>
        ))}
      </g>
      {inputs.map(([x, y], i) => <rect key={i} x={x - cell / 2 + 1.5} y={y - cell / 2 + 1.5} width={cell - 3} height={cell - 3} className="net-in" style={{ opacity: 0.1 + ((i * 37) % 64) / 90 }} />)}
      {Array.from({ length: 16 }, (_, j) => (
        <circle key={j} cx={hx} cy={hy(j)} r={hot === j ? 8 : 6} className={`net-h ${hot === j ? "on" : ""}`} tabIndex={0} aria-label={`Neurone caché ${j + 1}`}
          onPointerEnter={() => setHot(j)} onPointerLeave={() => setHot(null)} onFocus={() => setHot(j)} onBlur={() => setHot(null)} />
      ))}
      {Array.from({ length: 10 }, (_, k) => (
        <g key={k}><circle cx={ox} cy={oy(k)} r="9" className="net-o" /><text x={ox} y={oy(k)} dy="0.34em" textAnchor="middle" className="net-t">{k}</text></g>
      ))}
      <text x={gx} y={gy - 16} className="net-cap">64 pixels</text>
      <text x={hx} y="12" textAnchor="middle" className="net-cap">16 cachés · ReLU</text>
      <text x={ox} y="18" textAnchor="middle" className="net-cap">10 sorties</text>
    </svg>
  );
}
