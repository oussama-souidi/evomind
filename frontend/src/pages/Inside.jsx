import { useEffect, useMemo, useRef, useState } from "react";
import { useFetch } from "../lib/api.js";
import { CROSSOVER, int, num, pct } from "../lib/i18n.js";
import { PageHead, SectionHead } from "../components/ui.jsx";
import { PredictionGrid } from "../components/Digits.jsx";

const GENS = [5, 10, 20, 40, 70, 100, 150, 200];
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function rgb(v) {
  let h = getComputedStyle(document.documentElement).getPropertyValue(v).trim().replace("#", "");
  if (h.length === 3) h = [...h].map((c) => c + c).join(""); // the CSS minifier shortens #ffffff to #fff
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
}
const maxAbs = (...arrs) => Math.max(1e-9, ...arrs.flat(2).map(Math.abs));
// Colour scale for weight fields: the 98th percentile of |w|, so one outlier doesn't darken the rest.
const wScale = (...arrs) => { const a = arrs.flat(2).map(Math.abs).sort((x, y) => x - y); return Math.max(1e-9, a[Math.floor(a.length * 0.98)]); };

/** One hidden neuron's 64 incoming weights, laid back on the 8×8 pixel grid. Ochre: excites; green: inhibits. */
function Field({ w, scale, marks, tag, cls = "", title, onClick, active }) {
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current, C = 10;
    cv.width = cv.height = 8 * C;
    const ctx = cv.getContext("2d");
    const [g, p, n] = [rgb("--bg"), rgb("--w-pos"), rgb("--w-neg")];
    w.forEach((v, i) => {
      const t = Math.min(1, Math.abs(v) / scale), c = v >= 0 ? p : n;
      ctx.fillStyle = `rgb(${c.map((x, k) => Math.round(g[k] + (x - g[k]) * t)).join(",")})`;
      ctx.fillRect((i % 8) * C, Math.floor(i / 8) * C, C, C);
    });
    if (marks?.size) {
      ctx.strokeStyle = `rgb(${rgb("--ink").join(",")})`; ctx.lineWidth = 2;
      marks.forEach((i) => ctx.strokeRect((i % 8) * C + 1, Math.floor(i / 8) * C + 1, C - 2, C - 2));
    }
  }, [w, scale, marks]);
  const canvas = <canvas ref={ref} role="img" aria-label={title} />;
  return (
    <div className={`rf ${cls} ${active ? "focus" : ""}`}>
      {onClick ? <button type="button" onClick={onClick} aria-pressed={active} aria-label={title}>{canvas}</button> : canvas}
      {tag != null && <span className="rf-tag">{tag}</span>}
    </div>
  );
}

/** Accuracy per digit class: which digits the network has learned to read so far. */
function PerClass({ values, ghost }) {
  const W = 560, H = 120, c = W / 10;
  return (
    <svg className="votes" viewBox={`0 0 ${W} ${H + 24}`} role="img" aria-label={`Précision par chiffre : ${values.map((v, k) => `${k} ${Math.round(100 * v)} %`).join(", ")}`}>
      {values.map((v, k) => (
        <g key={k}>
          {ghost && <rect x={k * c + 6} y={H - ghost[k] * H} width={c - 12} height="2" fill="var(--ink)" />}
          <rect x={k * c + 6} y={H - v * H} width={c - 12} height={v * H} fill="var(--c-ga)" opacity="0.85" style={{ transition: "y .4s, height .4s" }} />
          <rect x={k * c + 6} y={H - v * H} width={c - 12} height="3" fill="var(--c-ga)" style={{ transition: "y .4s" }} />
          <text x={k * c + c / 2} y={H + 18} textAnchor="middle">{k}</text>
        </g>
      ))}
      <line x1="0" x2={W} y1={H} y2={H} stroke="var(--line-2)" />
    </svg>
  );
}

function Votes({ W2, focus, scale }) {
  const c = 22;
  return (
    <svg className="votes" viewBox={`0 0 ${16 * c + 28} ${10 * c + 22}`} role="img" aria-label="Poids de sortie : comment chaque neurone caché vote pour chaque chiffre">
      {W2.map((row, d) => (
        <g key={d}>
          <text x="10" y={d * c + c / 2 + 22} dy="0.35em" textAnchor="middle">{d}</text>
          {row.map((v, j) => (
            <rect key={j} x={28 + j * c + 1} y={22 + d * c + 1} width={c - 2} height={c - 2} fill={v >= 0 ? "var(--w-pos)" : "var(--w-neg)"}
              opacity={focus == null || focus === j ? 0.08 + 0.92 * Math.min(1, Math.abs(v) / scale) : 0.06} />
          ))}
        </g>
      ))}
      {Array.from({ length: 16 }, (_, j) => <text key={j} x={28 + j * c + c / 2} y="12" textAnchor="middle" fill={focus === j ? "var(--ink)" : undefined}>{j + 1}</text>)}
    </svg>
  );
}

export default function Inside() {
  const [seed, setSeed] = useState(0);
  const [kind, setKind] = useState("neuron");
  const [gen, setGen] = useState(100);
  const { data, error, loading } = useFetch(`/api/inside?seed=${seed}&crossover=${kind}&gen=${gen}`);

  return (
    <>
      <PageHead index="Intérieur" title="À l'intérieur de l'algorithme génétique"
        lead="Les vrais poids d'une exécution de l'algorithme génétique (100 réseaux, 300 générations) : ce que voit chaque neurone, comment deux parents se croisent, ce que change une mutation." />
      <div className="inside-controls">
        <label>Graine
          <select className="btn btn-ghost btn-sm" value={seed} onChange={(e) => setSeed(+e.target.value)}>
            {Array.from({ length: 5 }, (_, i) => <option key={i} value={i}>{i}</option>)}
          </select>
        </label>
        <label>Croisement
          <span className="seg" role="radiogroup" aria-label="Type de croisement">
            {Object.entries(CROSSOVER).map(([k, l]) => <button type="button" role="radio" aria-checked={kind === k} key={k} className={kind === k ? "on" : ""} onClick={() => setKind(k)}>{l}</button>)}
          </span>
        </label>
        <label>Génération du croisement
          <select className="btn btn-ghost btn-sm" value={gen} onChange={(e) => setGen(+e.target.value)}>
            {GENS.map((g) => <option key={g} value={g}>{g}</option>)}
          </select>
        </label>
        {loading && <span className="state" style={{ padding: 0 }}><span className="spinner" aria-hidden="true" />Évolution de 100 réseaux sur 300 générations…</span>}
      </div>
      {error && <div className="state-error" role="alert"><b>Impossible de charger.</b> {error}</div>}
      {data && <Body d={data} />}
    </>
  );
}

function Body({ d }) {
  return (
    <>
      <Timeline d={d} />
      <Crossing d={d} />
      <Mutation d={d} />
    </>
  );
}

function Timeline({ d }) {
  const [i, setI] = useState(d.timeline.length - 1);
  const [playing, setPlaying] = useState(false);
  const [focus, setFocus] = useState(null);
  useEffect(() => setI(d.timeline.length - 1), [d]);
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setI((k) => { if (k >= d.timeline.length - 1) { setPlaying(false); return k; } return k + 1; }), 700);
    return () => clearInterval(t);
  }, [playing, d]);
  const snap = d.timeline[i];
  // One scale for every generation, so growth or shrinkage of the weights stays visible while scrubbing.
  const scale = useMemo(() => wScale(...d.timeline.map((t) => t.net.W1)), [d]);
  const vs = useMemo(() => maxAbs(...d.timeline.map((t) => t.net.W2)), [d]);
  const bpScale = wScale(d.backprop.net.W1);
  const top = focus != null && snap.net.W2.map((row, k) => [k, row[focus]]).sort((a, b) => b[1] - a[1]).slice(0, 2).map(([k]) => k);
  return (
    <section className="inside-block first">
      <SectionHead index="Un réseau qui apprend" title="Le meilleur réseau, génération par génération" />
      <div className="readout" style={{ marginBottom: 24 }}>
        <div><span>Génération</span><b>{snap.gen}</b></div>
        <div><span>Précision validation</span><b>{pct(snap.val_acc)}</b></div>
        <div><span>Erreur</span><b>{num(snap.loss, 3)}</b></div>
      </div>
      <div className="timeline">
        <input type="range" min="0" max={d.timeline.length - 1} value={i} onChange={(e) => { setPlaying(false); setI(+e.target.value); }}
          aria-label="Génération" aria-valuetext={`génération ${snap.gen}`} />
        <div className="timeline-marks">{d.timeline.map((t) => <span key={t.gen}>{t.gen}</span>)}</div>
        <div><button type="button" className="btn btn-ghost btn-sm" onClick={() => { if (i >= d.timeline.length - 1) setI(0); setPlaying(!playing && !still()); }}>{playing ? "Pause" : "Rejouer l'évolution"}</button></div>
      </div>
      <div className="chart-pair" style={{ marginTop: 32 }}>
        <div className="panel">
          <h3 className="panel-title">Ses réponses sur 30 chiffres de test · {snap.pred.filter((p, k) => p === d.digits.truth[k]).length} justes</h3>
          <PredictionGrid images={d.digits.images} pred={snap.pred} truth={d.digits.truth} />
        </div>
        <div className="panel">
          <h3 className="panel-title">Précision par chiffre (validation)</h3>
          <PerClass values={snap.per_class} ghost={d.backprop_behaviour.per_class} />
          <p className="panel-note">Barres rouges : le meilleur réseau génétique à la génération {snap.gen}. Trait noir : la rétropropagation sur le même réseau. Au début, ses réponses se concentrent sur quelques chiffres ; certains chiffres s'apprennent bien plus tard que d'autres.</p>
        </div>
      </div>
      <h3 className="panel-title" style={{ marginTop: 40 }}>Et dans les poids ?</h3>
      <div className="lane" style={{ marginTop: 12 }}>
        <div className="lane-name"><b style={{ color: "var(--c-ga)" }}>Génétique</b><span>meilleur réseau, génération {snap.gen}</span></div>
        <div className="rf-row">
          {snap.net.W1.map((w, j) => (
            <Field key={j} w={w} scale={scale} tag={j + 1} title={`Neurone ${j + 1}`} active={focus === j} onClick={() => setFocus(focus === j ? null : j)} />
          ))}
        </div>
      </div>
      <div className="lane">
        <div className="lane-name"><b>Gradient</b><span>même réseau, même graine, rétropropagation · {pct(d.backprop.val_acc)}</span></div>
        <div className="rf-row">{d.backprop.net.W1.map((w, j) => <Field key={j} w={w} scale={bpScale} tag={j + 1} title={`Rétropropagation, neurone ${j + 1}`} />)}</div>
      </div>
      <div className="chart-pair" style={{ marginTop: 32 }}>
        <div className="panel">
          <h3 className="panel-title">Lire les champs</h3>
          <p className="panel-note">Chaque case est un neurone caché : ses 64 poids d'entrée replacés sur la grille 8 × 8 des pixels. Rouge : ce pixel l'active ; bleu : il l'éteint. D'une génération à l'autre, ces champs changent peu à l'œil, alors que les réponses ci-dessus changent beaucoup : quelques petits poids déplacés suffisent. Les champs de l'algorithme génétique restent granuleux même quand il lit bien : la sélection ne garde que ce qui améliore le score, sans jamais lisser les poids. Le gradient, lui, déplace chaque poids dans la direction utile : ses champs forment des taches plus cohérentes.</p>
          <div className="scale-key"><span>éteint</span><i /><span>active</span></div>
        </div>
        <div className="panel">
          <h3 className="panel-title">Les votes : 16 neurones → 10 chiffres</h3>
          <Votes W2={snap.net.W2} focus={focus} scale={vs} />
          <p className="panel-note">{focus == null ? "Cliquez un neurone pour isoler sa colonne." : `Le neurone ${focus + 1} pousse surtout vers les chiffres ${top.join(" et ")}.`}</p>
        </div>
      </div>
    </section>
  );
}

function Crossing({ d }) {
  const [A, B] = d.parents, C = d.child;
  const scale = wScale(A.net.W1, B.net.W1, C.net.W1);
  const shared = [...C.origin].filter((o) => o === "s").length;
  const tag = { a: "A", b: "B", mix: "A+B", s: "=" };
  const cls = { a: "from-a", b: "from-b", mix: "", s: "" };
  const cut = d.crossover === "one_point" ? C.origin.lastIndexOf("a") + 1 : null;
  const why = {
    neuron: "Chaque neurone caché passe entier d'un seul parent, avec ses 64 poids d'entrée, son biais et ses 10 poids de sortie : un détecteur de trait reste intact.",
    one_point: `La liste des 1 210 poids est coupée une fois, vers le poids n° ${int(cut)}. Avant la coupe, tout vient de A ; après, de B.${cut < 1024 ? ` Le neurone ${Math.floor(cut / 64) + 1} est coupé en deux : ses poids d'entrée viennent des deux parents.` : ""} Les poids de sortie d'un neurone sont loin de ses poids d'entrée dans la liste, donc ils peuvent venir de l'autre parent.`,
    none: "Sans croisement, l'enfant est une copie du parent A : seule la mutation le fera changer.",
  }[d.crossover];
  return (
    <section className="inside-block">
      <SectionHead index={`Croisement · génération ${d.gen}`} title="Croisement : deux parents, un enfant" />
      <p className="lead" style={{ marginTop: 0, marginBottom: 24 }}>
        Deux tournois de {d.tournament} réseaux désignent les parents. {why} {shared > 0 && `${int(shared)} des 1 210 poids sont déjà identiques chez les deux parents (marqués =) : à ce stade la population a convergé.`}
      </p>
      {[["A", "a", A, `rang ${A.rank} sur ${d.population}`], ["B", "b", B, `rang ${B.rank} sur ${d.population}`]].map(([n, k, p, sub]) => (
        <div className="lane" key={n}>
          <div className="lane-name"><b className={k}>Parent {n}</b><span>{sub} · {pct(p.val_acc)} en validation</span></div>
          <div className="rf-row">{p.net.W1.map((w, j) => <Field key={j} w={w} scale={scale} title={`Parent ${n}, neurone ${j + 1}`} />)}</div>
        </div>
      ))}
      <div className="lane">
        <div className="lane-name"><b>Enfant</b><span>{pct(C.val_acc)} en validation, avant mutation</span></div>
        <div className="rf-row">{C.net.W1.map((w, j) => <Field key={j} w={w} scale={scale} tag={tag[C.groups[j]]} cls={cls[C.groups[j]]} title={`Enfant, neurone ${j + 1}, vient de ${tag[C.groups[j]]}`} />)}</div>
      </div>
      <p className="panel-note" style={{ marginTop: 12 }}>Dans l'algorithme, un enfant ne croise ses parents qu'avec une probabilité de 0,7 ; ici le croisement est forcé pour être visible. Les opérateurs sont ceux de <code>src/ga.py</code>.</p>
    </section>
  );
}

function Mutation({ d }) {
  const C = d.child, M = d.mutant;
  const mutated = useMemo(() => new Set(M.mutated), [M.mutated]);
  const marks = useMemo(() => Array.from({ length: 16 }, (_, j) => new Set([...mutated].filter((g) => g < 1024 && Math.floor(g / 64) === j).map((g) => g % 64))), [mutated]);
  const delta = M.net.W1.map((row, j) => row.map((v, p) => v - C.net.W1[j][p]));
  const scale = wScale(C.net.W1, M.net.W1);
  const inW1 = M.mutated.filter((g) => g < 1024).length;
  return (
    <section className="inside-block">
      <SectionHead index="Mutation · même enfant" title="Mutation : un peu de bruit, au hasard" />
      <div className="readout" style={{ marginBottom: 20 }}>
        <div><span>Poids mutés</span><b>{M.mutated.length} / 1 210</b></div>
        <div><span>Taux</span><b>{num(100 * d.mutation_rate, 0)} %</b></div>
        <div><span>Amplitude σ</span><b>{num(d.sigma, 3)}</b></div>
        <div><span>Validation</span><b>{pct(C.val_acc)} → {pct(M.val_acc)}</b></div>
      </div>
      <p className="lead" style={{ marginTop: 0, marginBottom: 24 }}>
        Chaque poids a {num(100 * d.mutation_rate, 0)} chances sur 100 de recevoir un bruit gaussien d'écart-type σ. σ diminue de 0,1 à 0,01 au fil des
        générations : grands sauts au début, retouches fines à la fin. Ici, {inW1} des poids touchés sont des poids d'entrée (encadrés ci-dessous),
        les {M.mutated.length - inW1} autres sont des biais ou des poids de sortie.
      </p>
      <div className="lane">
        <div className="lane-name"><b>Avant</b><span>l'enfant du croisement</span></div>
        <div className="rf-row">{C.net.W1.map((w, j) => <Field key={j} w={w} scale={scale} title={`Avant mutation, neurone ${j + 1}`} />)}</div>
      </div>
      <div className="lane">
        <div className="lane-name"><b>Après</b><span>pixels mutés encadrés</span></div>
        <div className="rf-row">{M.net.W1.map((w, j) => <Field key={j} w={w} scale={scale} marks={marks[j]} title={`Après mutation, neurone ${j + 1}, ${marks[j].size} poids mutés`} />)}</div>
      </div>
      <div className="lane">
        <div className="lane-name"><b>Écart</b><span>après − avant, amplifié</span></div>
        <div className="rf-row">{delta.map((w, j) => <Field key={j} w={w} scale={Math.max(1e-9, M.delta_max)} title={`Écart, neurone ${j + 1}`} />)}</div>
      </div>
      <p className="panel-note" style={{ marginTop: 12 }}>La plupart des mutations changent peu le score ; la sélection garde celles qui aident et oublie les autres. Les deux meilleurs réseaux de chaque génération ne sont jamais mutés (élitisme).</p>
    </section>
  );
}
