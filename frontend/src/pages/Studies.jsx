import { useFetch } from "../lib/api.js";
import { DASHES, SERIES, STUDY, pct, variantLabel } from "../lib/i18n.js";
import { MissingStudy, StudyBars, StudyCurves, StudyDownload, SummaryTable } from "../components/Study.jsx";
import { ErrorState, Fig, Loading, PageHead } from "../components/ui.jsx";

const color = (_, i) => SERIES[i % SERIES.length];
const dash = (_, i) => DASHES[i % DASHES.length];

export default function Studies({ study: picked, navigate }) {
  const names = Object.keys(STUDY);
  const name = names.includes(picked) ? picked : names[0];
  const { data, error, loading, reload } = useFetch(`/api/studies/${name}`);
  return (
    <>
      <PageHead index="Études" title="Ce qui fait marcher l'évolution"
        lead="Chaque étude change un seul réglage de l'algorithme génétique et garde les autres par défaut (5 graines par variante)." />
      <nav className="tabs" aria-label="Études">
        {names.map((n) => (
          <a key={n} href={`#/studies/${n}`} aria-current={n === name ? "page" : undefined} onClick={(e) => { e.preventDefault(); navigate(`/studies/${n}`); }}>{STUDY[n][0]}</a>
        ))}
      </nav>
      {error ? <ErrorState error={error} onRetry={reload} /> : loading && !data ? <Loading /> : data.name === name && <Body study={data} name={name} reload={reload} />}
    </>
  );
}

function Body({ study, name, reload }) {
  const best = study.summary.length ? study.summary.reduce((a, b) => (b.test_acc > a.test_acc ? b : a)) : null;
  const meanStd = study.summary.reduce((a, s) => a + (s.test_std || 0), 0) / (study.summary.length || 1);
  return (
    <div className="stack">
      <div className="study-top">
        <div>
          <p className="eyebrow">Question</p>
          <h2>{STUDY[name][1]}</h2>
        </div>
        {best && (
          <p className="caveat">
            <b>Meilleur réglage : {variantLabel(best.variant)}, {pct(best.test_acc)}.</b> Les résultats varient d'environ {pct(meanStd)} d'une
            graine à l'autre : un écart plus petit peut relever du hasard. Les réglages ont été changés un par un.
          </p>
        )}
      </div>
      <MissingStudy study={study} onDone={reload} />
      {study.runs.length > 0 && (
        <>
          <div className="fig-pair" style={{ gridTemplateColumns: "1.5fr 1fr" }}>
            <StudyCurves study={study} color={color} dash={dash} n={1} height={320} />
            <StudyBars study={study} color={color} n={2} height={320} />
          </div>
          <Fig n={3} title="Résumé par variante"><SummaryTable study={study} color={color} /></Fig>
          <StudyDownload study={study} />
        </>
      )}
    </div>
  );
}
