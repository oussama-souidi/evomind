import { useEffect, useRef, useState } from "react";
import { useFetch } from "./lib/api.js";
import { GLOSSARY } from "./lib/i18n.js";
import { ErrorState, Loading } from "./components/ui.jsx";
import Overview from "./pages/Overview.jsx";
import Run from "./pages/Run.jsx";
import Inside from "./pages/Inside.jsx";
import Compare from "./pages/Compare.jsx";
import Studies from "./pages/Studies.jsx";
import Runs from "./pages/Runs.jsx";

const NAV = [["/", "Aperçu"], ["/run", "Expérience"], ["/inside", "Intérieur"], ["/compare", "Comparaison"], ["/studies", "Études"], ["/runs", "Historique"]];
const TITLES = Object.fromEntries(NAV);

const readHash = () => (location.hash.replace(/^#/, "") || "/");

export default function App() {
  const [path, setPath] = useState(readHash);
  const [glossary, setGlossary] = useState(false);
  const meta = useFetch("/api/meta");

  useEffect(() => {
    const on = () => { setPath(readHash()); window.scrollTo({ top: 0 }); };
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);
  const navigate = (p) => { if (readHash() !== p) location.hash = p; };

  const [, section, arg] = path.split("/");
  const root = `/${section || ""}`;
  useEffect(() => { document.title = `${TITLES[root] || "EvoMind"} · EvoMind AI`; }, [root]);

  let page;
  if (meta.error) page = <ErrorState error={meta.error} onRetry={meta.reload} />;
  else if (!meta.data) page = <Loading label="Connexion au serveur" />;
  else if (root === "/run") page = <Run meta={meta.data} />;
  else if (root === "/inside") page = <Inside />;
  else if (root === "/compare") page = <Compare />;
  else if (root === "/studies") page = <Studies study={arg} navigate={navigate} />;
  else if (root === "/runs") page = <Runs />;
  else page = <Overview meta={meta.data} />;

  return (
    <>
      <a className="skip" href="#main">Aller au contenu</a>
      <header className="topbar">
        <div className="wrap topbar-in">
          <a className="brand" href="#/"><span>EvoMind<b>.</b></span><small>algorithme génétique vs rétropropagation</small></a>
          <nav className="nav" aria-label="Pages">
            {NAV.map(([p, l]) => <a key={p} href={`#${p}`} aria-current={root === p ? "page" : undefined}>{l}</a>)}
          </nav>
          <button className="gl-btn" onClick={() => setGlossary(true)}>Glossaire</button>
        </div>
      </header>
      <main id="main" className="page wrap" key={root}>{page}</main>
      <footer className="footer wrap">
        <span>EvoMind AI · Techniques de calcul intelligent · 3IDL</span>
        <span>NumPy · PyTorch · scikit-learn · React</span>
      </footer>
      <Glossary open={glossary} onClose={() => setGlossary(false)} />
    </>
  );
}

function Glossary({ open, onClose }) {
  const ref = useRef(null);
  useEffect(() => {
    const d = ref.current;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);
  return (
    <dialog className="drawer" ref={ref} onClose={onClose} onClick={(e) => e.target === ref.current && onClose()} aria-labelledby="gl-title">
      <div className="drawer-in">
        <div className="drawer-head">
          <h2 id="gl-title">Glossaire</h2>
          <button className="icon-btn" onClick={onClose} aria-label="Fermer le glossaire">
            <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M6 6l12 12M18 6L6 18" /></svg>
          </button>
        </div>
        <dl>{GLOSSARY.map(([t, d]) => <div key={t}><dt>{t}</dt><dd>{d}</dd></div>)}</dl>
      </div>
    </dialog>
  );
}
