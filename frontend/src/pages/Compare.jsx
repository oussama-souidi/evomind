import { useFetch } from "../lib/api.js";
import { METHOD, VARIANT_METHOD, pct, sci } from "../lib/i18n.js";
import { MissingStudy, StudyBars, StudyCurves, StudyDownload, SummaryTable } from "../components/Study.jsx";
import { CountUp, ErrorState, Fig, Loading, PageHead } from "../components/ui.jsx";

const color = (v) => METHOD[VARIANT_METHOD[v]]?.color;
const dash = (v) => METHOD[VARIANT_METHOD[v]]?.dash;

export default function Compare() {
  const { data, error, loading, reload } = useFetch("/api/studies/compare");
  return (
    <>
      <PageHead index="Comparaison" title="Génétique, gradient, hasard"
        lead="Mêmes données, même réseau, réglages par défaut, 5 exécutions par méthode. Le jeu de test n'est utilisé qu'une fois, à la fin." />
      {error ? <ErrorState error={error} onRetry={reload} /> : loading && !data ? <Loading /> : <Body study={data} reload={reload} />}
    </>
  );
}

function Body({ study, reload }) {
  const s = Object.fromEntries(study.summary.map((r) => [VARIANT_METHOD[r.variant], r]));
  const best = study.summary.length ? study.summary.reduce((a, b) => (b.test_acc > a.test_acc ? b : a)) : null;
  return (
    <div className="stack">
      <MissingStudy study={study} onDone={reload} />
      {s.ga && s.backprop && s.random && (
        <dl className="stats stats-3">
          <div><dt>La plus précise</dt><dd style={{ color: color(best.variant) }}><CountUp value={best.test_acc} format={pct} /></dd><p>{METHOD[VARIANT_METHOD[best.variant]].label}</p></div>
          <div><dt>Calcul économisé par la rétropropagation</dt><dd><CountUp value={s.ga.compute / s.backprop.compute} format={(v) => `${Math.round(v)}×`} /></dd><p>{sci(s.backprop.compute)} contre {sci(s.ga.compute)} images</p></div>
          <div><dt>Gain de l'évolution sur le hasard</dt><dd style={{ color: "var(--c-ga)" }}><CountUp value={100 * (s.ga.test_acc - s.random.test_acc)} format={(v) => `+${Math.round(v)} pts`} /></dd><p>{pct(s.ga.test_acc)} contre {pct(s.random.test_acc)} à calcul égal</p></div>
        </dl>
      )}
      {study.runs.length > 0 && (
        <>
          <div className="fig-pair" style={{ gridTemplateColumns: "1.5fr 1fr" }}>
            <StudyCurves study={study} color={color} dash={dash} n={1} height={320} />
            <StudyBars study={study} color={color} n={2} height={320} />
          </div>
          <Fig n={3} title="Résumé par méthode"><SummaryTable study={study} color={color} /></Fig>
          <StudyDownload study={study} />
        </>
      )}
    </div>
  );
}
