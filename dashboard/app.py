"""EvoMind AI dashboard: run experiments live and explore saved results.

    docker compose up        ->  http://localhost:8501

Design adapted from artcraft-design.md: near-black stage, white Inter type, hairline borders, almost no colour.
The one flourish is the pointer-reactive dot field in the hero. Colour is reserved for chart data.
"""
import math
import time
from dataclasses import fields
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from src.data import digit_grid, load_splits
from src.ga import CROSSOVERS
from src.model import N_PARAMS, predict
from src.run_experiment import METHODS, RESULTS, SPLIT_SEED, load_runs, new_run_dir, run
from src.study import STUDIES, load_study, run_study, summarize

st.set_page_config(page_title="EvoMind AI", page_icon=":material/biotech:", layout="wide")

FONT = "Inter, 'Inter Fallback', system-ui, sans-serif"
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root {
  --border: #f2f1ee; --text: #ffffff; --ink: #0b0b0c; --base: #000000; --muted: #121316;
  --strong: rgba(24,25,29,.95); --dim: rgba(255,255,255,.72); --line: rgba(242,241,238,.16);
  --line-hover: rgba(242,241,238,.5); --ghost: rgba(242,241,238,.4);
  --ease: cubic-bezier(.2,.7,.2,1); --inst: 120ms; --fast: 150ms;
}
.stApp, .stApp :is(p, li, label, input, textarea, button, th, td, h1, h2, h3, h4, h5, a, span:not([data-testid="stIconMaterial"]),
  [data-testid="stMetricValue"] div, [data-testid="stMetricLabel"] div, [data-testid="stCaptionContainer"]),
.stApp [data-testid="stMarkdownContainer"] *:not([data-testid="stIconMaterial"]):not(code) {
  font-family: Inter, "Inter Fallback", system-ui, sans-serif; -webkit-font-smoothing: antialiased;
}
[data-testid="stDecoration"] { display: none; }
header[data-testid="stHeader"] { background: var(--strong); backdrop-filter: blur(12px); border-bottom: 1px solid var(--line); }
.block-container { max-width: 1188px; padding: 88px 24px 112px; }
.stApp h1 { font-weight: 600; letter-spacing: -0.04em; line-height: 1.05; }
.stApp h2, .stApp h3, .stApp h4, .stApp h5 { font-weight: 600; letter-spacing: -0.02em; }
.stApp [data-testid="stMarkdownContainer"] > p { max-width: 80ch; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--dim); }
:focus-visible { outline: 2px solid var(--border) !important; outline-offset: 3px; border-radius: 6px; }

/* Buttons: white primary, ghost secondary */
.stApp button[kind="primary"], .stApp button[kind="primaryFormSubmit"] {
  background: #fff; color: var(--ink); border: 1px solid var(--border); border-radius: 10px; min-height: 44px;
  font-weight: 500; transition: background var(--inst), transform var(--inst);
}
.stApp button[kind="primary"] p, .stApp button[kind="primaryFormSubmit"] p { color: var(--ink); font-weight: 500; }
.stApp button[kind="primary"]:hover, .stApp button[kind="primaryFormSubmit"]:hover { background: #e4e3df; color: var(--ink); border-color: var(--border); }
.stApp button[kind="primary"]:active, .stApp button[kind="primaryFormSubmit"]:active { transform: scale(.97); }
.stApp button[kind="secondary"] { background: transparent; border: 1px solid var(--ghost); border-radius: 10px; min-height: 44px; }
.stApp button[kind="secondary"]:hover { background: rgba(255,255,255,.1); border-color: var(--ghost); color: #fff; }
.block-container [data-testid="stPageLink-NavLink"] {
  border: 1px solid var(--ghost); border-radius: 10px; min-height: 44px; padding: 10px 20px; transition: background var(--inst);
}
.block-container [data-testid="stPageLink-NavLink"]:hover { background: rgba(255,255,255,.1); }

/* Surfaces */
[data-testid="stMetric"] { background: var(--muted); border: 1px solid var(--line); border-radius: 16px; padding: 16px 20px; }
[data-testid="stMetricValue"] { font-weight: 600; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 12px; background: transparent; }
[data-testid="stForm"] { border: 1px solid var(--line); border-radius: 16px; padding: 24px; background: var(--muted); }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; }

.ev-index { font-size: 14px; line-height: 24px; color: var(--dim); display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.ev-index::after { content: ""; width: 48px; height: 1px; background: var(--line); }
.ev-h2 { font-size: clamp(32px, 5vw, 52px) !important; line-height: 1.08 !important; font-weight: 600 !important;
         letter-spacing: -0.03em !important; max-width: 760px; margin: 0 !important; padding: 0 !important; }
.ev-lead { font-size: 18px; line-height: 28px; color: var(--dim); max-width: 560px; margin: 16px 0 0; }
.ev-section { border-top: 1px solid var(--line); padding-top: 72px; margin-top: 72px; }
.ev-card { background: var(--muted); border: 1px solid var(--line); border-radius: 16px; padding: 32px; height: 100%;
           display: flex; flex-direction: column; gap: 10px;
           transition: transform var(--fast) var(--ease), border-color var(--fast) var(--ease); }
.ev-card:hover { transform: translateY(-6px); border-color: var(--line-hover); }
.ev-card .label { font-size: 14px; color: var(--dim); display: flex; align-items: center; gap: 10px; }
.ev-card .value { font-size: 48px; line-height: 1; font-weight: 600; letter-spacing: -0.04em; color: #fff; font-variant-numeric: tabular-nums; }
.ev-card .sub { font-size: 14px; color: var(--dim); }
.ev-card h3 { font-size: 24px; line-height: 32px; margin: 0; padding: 0; }
.ev-card p { margin: 0; color: var(--dim); font-size: 16px; line-height: 24px; }
.ev-n { font-size: 14px; display: flex; gap: 10px; } .ev-n b { color: #fff; } .ev-n span { color: var(--dim); }
.ev-swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.ev-note { border: 1px solid var(--line); border-radius: 16px; padding: 20px 24px; color: var(--dim); }
.ev-note b { color: #fff; font-weight: 600; }
.ev-label { font-size: 14px; color: var(--dim); margin: 8px 0 4px; }

.ev-marquee { border-block: 1px solid var(--line); background: var(--base); padding: 20px 0; overflow: hidden; margin: 8px 0 0; }
.ev-track { display: flex; width: max-content; animation: ev-slide 32s linear infinite; }
.ev-marquee:hover .ev-track { animation-play-state: paused; }
.ev-marquee ul { display: flex; list-style: none; margin: 0 !important; padding: 0 !important; }
.ev-marquee li { padding: 0 32px; margin: 0 !important; font-size: 18px; font-weight: 500; white-space: nowrap; color: #fff; }
.ev-marquee li::before { content: "▪"; margin-right: 10px; color: var(--dim); }
@keyframes ev-slide { to { transform: translateX(-50%); } }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; animation: none !important; }
}
</style>
""", unsafe_allow_html=True)

# Colour is for data only. Dark-mode steps of the validated categorical palette; colour follows the entity.
# Colour is for data only. Dark-mode steps of the validated categorical palette; colour follows the entity.
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500"]
DASHES = ["solid", "dash", "dot", "dashdot"]  # second channel so series never differ by hue alone

# UI language: French. Saved results keep their English labels on disk; they are translated for display only.
METHOD_FR = {"ga": "Algorithme génétique", "random": "Recherche aléatoire", "backprop": "Rétropropagation"}
VARIANT_FR = {"Genetic Algorithm": "Algorithme génétique", "Random search": "Recherche aléatoire",
              "Backpropagation": "Rétropropagation"}
METHOD_COLOR = {"Algorithme génétique": SERIES[0], "Recherche aléatoire": SERIES[1], "Rétropropagation": SERIES[2]}
CROSSOVER_FR = {"neuron": "par neurone", "one_point": "en un point", "none": "aucun"}
METHOD_PLAIN = {
    "ga": "Faire évoluer une population de réseaux : garder les meilleurs, les croiser, les muter, recommencer.",
    "random": "Tirer des réseaux au hasard et garder le meilleur. La référence sans apprentissage.",
    "backprop": "Suivre le gradient de l'erreur, un mini-lot à la fois.",
}
LABELS = {
    "pop_size": "Taille de la population", "generations": "Générations", "tournament_size": "Taille du tournoi",
    "n_elite": "Élites", "crossover": "Croisement", "crossover_prob": "Probabilité de croisement",
    "mutation_rate": "Taux de mutation (par poids)", "sigma_start": "Amplitude de mutation, début",
    "sigma_end": "Amplitude de mutation, fin", "seed": "Graine aléatoire", "epochs": "Époques max.",
    "lr": "Taux d'apprentissage", "batch_size": "Taille de lot", "patience": "Patience (arrêt anticipé)",
}
HELP = {
    "pop_size": "Nombre de réseaux dans chaque génération.",
    "generations": "Nombre de cycles sélection, croisement, mutation. Plus de cycles coûtent plus et donnent souvent un meilleur score.",
    "tournament_size": "Réseaux en compétition pour devenir parent. Plus grand : seuls les plus forts se reproduisent.",
    "n_elite": "Meilleurs réseaux recopiés tels quels dans la génération suivante. Doit être inférieur à la population.",
    "crossover": "par neurone : chaque neurone caché vient entier d'un parent. en un point : on coupe la liste des poids une fois. aucun : mutation seule.",
    "crossover_prob": "Probabilité qu'un enfant croise deux parents au lieu d'en copier un.",
    "mutation_rate": "Probabilité que chaque poids reçoive un bruit aléatoire.",
    "sigma_start": "Amplitude du bruit à la première génération.",
    "sigma_end": "Amplitude du bruit à la dernière génération.",
    "seed": "Même graine et mêmes paramètres : même résultat.",
    "epochs": "Passages sur les données d'entraînement. L'entraînement s'arrête plus tôt si la validation ne progresse plus.",
    "lr": "Taille de chaque pas de gradient.", "batch_size": "Images d'entraînement par pas de gradient.",
    "patience": "Époques sans amélioration en validation avant l'arrêt.",
}
BOUNDS = {  # enforced at the field, so most mistakes cannot be submitted
    "pop_size": (2, 1000), "generations": (1, 5000), "tournament_size": (1, 1000), "n_elite": (0, 999),
    "crossover_prob": (0.0, 1.0), "mutation_rate": (0.0, 1.0), "sigma_start": (0.001, 5.0), "sigma_end": (0.001, 5.0),
    "seed": (0, 2**31 - 1), "epochs": (1, 1000), "lr": (0.0001, 1.0), "batch_size": (1, 1077), "patience": (1, 1000),
}
BASIC = {"ga": ["pop_size", "generations", "crossover", "seed"], "random": ["pop_size", "generations", "seed"],
         "backprop": ["epochs", "lr", "seed"]}
STUDY_INFO = {
    "crossover": ("Type de croisement", "Croiser des neurones entiers bat-il la coupe de la liste des poids, ou l'absence de croisement ?"),
    "population": ("Taille de population", "À calcul égal, vaut-il mieux une petite population longtemps ou une grande peu de temps ?"),
    "mutation_rate": ("Taux de mutation", "À quelle fréquence faut-il muter un poids ?"),
    "mutation_sigma": ("Amplitude de mutation", "Les mutations doivent-elles diminuer au fil du temps ou garder la même taille ?"),
    "crossover_prob": ("Probabilité de croisement", "À quelle fréquence les enfants doivent-ils croiser deux parents ?"),
    "generations": ("Générations", "Combien apporte un temps de recherche plus long ?"),
}
COLS_FR = {
    "step": "étape", "train_loss": "erreur (meilleur)", "mean_loss": "erreur (moyenne)", "train_acc": "précision entraînement",
    "val_acc": "précision validation", "compute": "calcul", "time": "temps (s)", "variant": "variante", "seed": "graine",
    "test_acc": "précision test", "test_std": "écart-type", "time_s": "durée (s)", "seeds": "exécutions",
}
MARQUEE = ["1 797 chiffres manuscrits", "Réseau 64 → 16 → 10", "1 210 poids", "Sélection par tournoi",
           "Croisement par neurone", "Mutation gaussienne", "Élitisme", "Référence Adam",
           "Contrôle par recherche aléatoire", "5 graines par résultat"]
GLOSSARY = """
**Précision.** Part des chiffres correctement classés. La précision en test porte sur des chiffres jamais vus à l'entraînement.

**Ensemble de validation.** Chiffres servant à choisir le meilleur modèle pendant l'entraînement. Le test est réservé au score final.

**Calcul.** Nombre d'images passées dans le réseau. L'unité commune pour comparer les méthodes.

**Génération, époque.** Un cycle d'évolution ; un passage de la rétropropagation sur les données d'entraînement.

**Graine.** Point de départ de l'aléatoire. Chaque résultat est la moyenne de 5 graines.
"""

HERO = """<!doctype html><html lang="fr"><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
<style>
html,body{margin:0;height:100%;background:#0b0b0c;color:#fff;font-family:Inter,system-ui,sans-serif;-webkit-font-smoothing:antialiased;overflow:hidden}
.hero{position:relative;height:100%;display:flex;align-items:center;overflow:hidden}
canvas{position:absolute;inset:0;width:100%;height:100%}
.mark{position:absolute;left:50%;bottom:-.18em;transform:translateX(-50%);font-size:clamp(120px,22vw,300px);font-weight:700;
  letter-spacing:-.05em;line-height:1;color:transparent;-webkit-text-stroke:1px rgba(242,241,238,.16);white-space:nowrap;
  pointer-events:none;user-select:none}
.c{position:relative;max-width:900px;padding-bottom:40px}
h1{font-size:clamp(44px,7.5vw,92px);line-height:1;font-weight:600;letter-spacing:-.04em;margin:0}
h1 span{display:inline-block;opacity:0;transform:translateY(.4em);animation:up .8s cubic-bezier(.2,.7,.2,1) forwards}
p{font-size:18px;line-height:28px;color:rgba(255,255,255,.72);max-width:560px;margin:24px 0 0;opacity:0;
  transform:translateY(12px);animation:up .8s cubic-bezier(.2,.7,.2,1) .5s forwards}
@keyframes up{to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){h1 span,p{animation:none;opacity:1;transform:none}}
</style></head><body>
<div class="hero" id="hero">
<canvas id="c" aria-hidden="true"></canvas>
<div class="mark" aria-hidden="true">EVOMIND</div>
<div class="c"><h1 aria-label="__TITLE__">__WORDS__</h1><p>__SUB__</p></div>
</div>
<script>
const cv=document.getElementById('c'),ctx=cv.getContext('2d'),hero=document.getElementById('hero');
const still=matchMedia('(prefers-reduced-motion: reduce)').matches,G=38;
let W=0,H=0,t=0,mx=-999,my=-999;
function size(){const d=Math.min(devicePixelRatio||1,2);W=cv.clientWidth;H=cv.clientHeight;cv.width=W*d;cv.height=H*d;ctx.setTransform(d,0,0,d,0,0)}
function frame(){ctx.clearRect(0,0,W,H);
  for(let gx=G/2;gx<W;gx+=G)for(let gy=G/2;gy<H;gy+=G){
    let ox=Math.sin(gy*.02+t)*3,oy=Math.cos(gx*.02+t)*3;
    const dx=mx-gx,dy=my-gy,k=Math.max(0,1-Math.hypot(dx,dy)/170);ox+=dx*k*.35;oy+=dy*k*.35;
    ctx.beginPath();ctx.arc(gx+ox,gy+oy,1+k*2.4,0,6.283);ctx.fillStyle='rgba(242,241,238,'+(.16+k*.7)+')';ctx.fill()}
  if(!still)t+=.014;requestAnimationFrame(frame)}
hero.addEventListener('pointermove',e=>{const r=cv.getBoundingClientRect();mx=e.clientX-r.left;my=e.clientY-r.top});
hero.addEventListener('pointerleave',()=>{mx=my=-999});
addEventListener('resize',size);size();frame();
</script></body></html>"""




# ---------------------------------------------------------------- helpers
@st.cache_data
def get_splits():
    return load_splits(SPLIT_SEED)


def num(x: float, digits: int = 1) -> str:
    """French decimal comma: 94.5 -> '94,5'."""
    return f"{x:.{digits}f}".replace(".", ",")


def pct(x: float) -> str:
    return f"{num(100 * x)} %"


def sci(x: float) -> str:
    """3.24e7 -> '3,2 × 10⁷'."""
    if not x:
        return "0"
    e = math.floor(math.log10(abs(x)))
    return f"{num(x / 10**e)} × 10{str(e).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def secs(x: float) -> str:
    return f"{num(x)} s"


def fr_variant(v: str) -> str:
    """Display label for a saved study variant (stored in English)."""
    if v in VARIANT_FR:
        return VARIANT_FR[v]
    for a, b in ((".", ","), ("crossover=", "croisement="), ("neuron", "par neurone"), ("one_point", "en un point"),
                 ("none", "aucun"), ("gens=", "gén.="), ("rate=", "taux="), ("sigma", "σ"), ("fixed", "fixe"),
                 ("->", "→"), ("p_cx=", "p_crois.=")):
        v = v.replace(a, b)
    return v


def study(name: str) -> pd.DataFrame:
    df = load_study(name)
    if len(df):
        df["variant"] = df.variant.cat.rename_categories(fr_variant)
    return df


def html(markup: str):
    # Markdown treats indented lines as code, so flatten the markup before rendering.
    st.markdown(" ".join(line.strip() for line in markup.splitlines() if line.strip()), unsafe_allow_html=True)


def section(index: str, title: str, lead: str = "", first: bool = False):
    html(f"""<div class="{'' if first else 'ev-section'}"><div class="ev-index">{index}</div>
         <h2 class="ev-h2">{title}</h2>{f'<p class="ev-lead">{lead}</p>' if lead else ''}</div>""")


def page_header(index: str, title: str, lead: str):
    html(f'<div class="ev-index">{index}</div>')
    st.title(title)
    html(f'<p class="ev-lead" style="margin-top:0">{lead}</p>')
    st.write("")


def stat_card(label: str, value: str, sub: str, color: str | None = None):
    swatch = f'<span class="ev-swatch" style="background:{color}" aria-hidden="true"></span>' if color else ""
    html(f'<div class="ev-card"><div class="label">{swatch}{label}</div><div class="value">{value}</div>'
         f'<div class="sub">{sub}</div></div>')


def text_card(kicker: str, title: str, body: str):
    html(f'<div class="ev-card"><div class="ev-n">{kicker}</div><h3>{title}</h3><p>{body}</p></div>')


def note(lead: str, body: str):
    html(f'<div class="ev-note"><b>{lead}</b> {body}</div>')


def history_of(run_dir: str) -> pd.DataFrame:
    return pd.read_csv(Path(run_dir) / "history.csv")


def show_digits(images, titles):
    fig = digit_grid(images, titles, dark=True)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def styled(fig, pct_y=True):
    fig.update_traces(line_width=2, selector=dict(type="scatter"))
    # Title on its own line, legend between title and plot, so they never overlap. separators: French decimals.
    fig.update_layout(font_family=FONT, font_color="rgba(255,255,255,.72)", title_font_color="#ffffff", title_font_size=16,
                      title_font_family=FONT, legend_font_family=FONT,
                      title=dict(x=0, xanchor="left", y=0.98, yanchor="top"), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", hoverlabel_font_family=FONT, margin=dict(t=100, l=8, r=8, b=8),
                      separators=", ",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""))
    fig.update_xaxes(gridcolor="rgba(242,241,238,.08)", zeroline=False, linecolor="rgba(242,241,238,.16)")
    fig.update_yaxes(gridcolor="rgba(242,241,238,.08)", zeroline=False)
    if pct_y:
        fig.update_yaxes(tickformat=".0%")
    return fig


def chart(fig, data: pd.DataFrame, how_to_read: str | None = None, key: str | None = None):
    """Chart, one line on how to read it, and a table alternative for screen readers."""
    st.plotly_chart(fig, use_container_width=True, key=key)
    if how_to_read:
        st.caption(how_to_read)
    with st.expander("Afficher les valeurs"):
        st.dataframe(data.rename(columns=COLS_FR), use_container_width=True, hide_index=True)


def progress_figs(hist: pd.DataFrame, x_title: str):
    loss_cols = [c for c in ("train_loss", "mean_loss") if c in hist]
    names = {"train_loss": "Meilleur réseau", "mean_loss": "Moyenne de la population"}
    long = hist.melt(id_vars="step", value_vars=loss_cols, var_name="series", value_name="loss")
    long["series"] = long.series.map(names)
    loss = px.line(long, x="step", y="loss", color="series", line_dash="series", title="Erreur d'entraînement",
                   color_discrete_sequence=SERIES, line_dash_sequence=DASHES,
                   labels={"step": x_title, "loss": "Entropie croisée", "series": "Série"})
    acc = px.line(hist, x="step", y="val_acc", title="Précision de validation",
                  color_discrete_sequence=SERIES, labels={"step": x_title, "val_acc": "Précision"})
    acc.update_yaxes(range=[0, 1])
    return styled(loss, pct_y=False).update_layout(hovermode="x unified"), styled(acc).update_layout(hovermode="x unified")


def summary_table(summary: pd.DataFrame):
    t = summary.reset_index().rename(columns={
        "variant": "Variante", "test_acc": "Précision test", "test_std": "Écart-type", "val_acc": "Précision validation",
        "compute": "Calcul", "time_s": "Durée", "seeds": "Exécutions"})
    st.dataframe(t.style.format({"Précision test": pct, "Écart-type": pct, "Précision validation": pct,
                                 "Calcul": sci, "Durée": secs}), use_container_width=True, hide_index=True)


def study_charts(name: str, df: pd.DataFrame, summary: pd.DataFrame, colors):
    kw = dict(color_discrete_map=colors) if isinstance(colors, dict) else dict(color_discrete_sequence=colors)
    order = {"variant": list(dict.fromkeys(df.variant))}
    s = summary.reset_index()
    bars = px.bar(s, x="variant", y="test_acc", error_y="test_std", color="variant", text=s.test_acc.map(pct),
                  title="Précision en test", category_orders=order, **kw,
                  labels={"variant": "", "test_acc": "Précision en test"})
    bars = styled(bars).update_layout(showlegend=False).update_yaxes(range=[0, 1])
    bars.update_traces(textposition="inside", insidetextanchor="middle", textfont=dict(size=14, color="#fff"),
                       marker_line_width=0, error_y_color="rgba(255,255,255,.72)")

    long = pd.concat([history_of(r.dir).assign(variant=r.variant, seed=r.seed) for r in df.itertuples()])
    long = long[long.compute > 0]  # log axis; backprop's untrained epoch 0 has compute 0
    curves = px.line(long, x="compute", y="val_acc", color="variant", line_dash="variant", line_group="seed",
                     log_x=True, title="Précision selon le calcul", category_orders=order, line_dash_sequence=DASHES,
                     hover_data={"seed": True, "step": True}, **kw,
                     labels={"compute": "Calcul (images traitées, échelle log)", "val_acc": "Précision de validation",
                             "variant": "Variante", "seed": "Graine", "step": "Étape"})
    curves = styled(curves).update_traces(line_width=1.5).update_xaxes(dtick=1)  # one tick per decade

    c1, c2 = st.columns(2, gap="large")
    with c1:
        chart(bars, s, key=f"bars-{name}", how_to_read="Moyenne de 5 exécutions. La moustache montre la dispersion entre exécutions.")
    with c2:
        chart(curves, long[["variant", "seed", "step", "compute", "val_acc"]], key=f"curves-{name}",
              how_to_read="Une ligne par exécution. Plus à gauche : même précision avec moins de calcul.")


def missing_study(name: str, have: int, expected: int) -> bool:
    """Incomplete-study state with an action. Returns True when there is nothing to show yet."""
    note(f"{have} exécutions sur {expected} enregistrées.",
         f"Lancez l'étude pour remplir cette page, ou depuis un terminal : "
         f"<code>docker compose run --rm app python -m src.study {name}</code>")
    st.write("")
    if st.button("Lancer cette étude", key=f"run-{name}", type="primary"):
        with st.spinner("5 graines par variante en cours. Comptez une à deux minutes."):
            run_study(name, get_splits())
        st.rerun()
    return have == 0


# ---------------------------------------------------------------- pages
def page_overview():
    splits = get_splits()
    title = "L'évolution face aux gradients."
    words = "".join(f'<span aria-hidden="true" style="animation-delay:{i * 90}ms">{w}&nbsp;</span>'
                    for i, w in enumerate(title.split()))
    sub = ("EvoMind entraîne un même petit réseau de neurones à lire des chiffres manuscrits de trois façons : "
           "un algorithme génétique écrit de zéro, la rétropropagation et une recherche aléatoire. "
           "Mêmes données, même réseau, même mesure du calcul.")
    components.html(HERO.replace("__TITLE__", title).replace("__WORDS__", words).replace("__SUB__", sub), height=460)

    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("Lancer une expérience", type="primary", use_container_width=True):
        st.switch_page(PAGE_RUN)
    c2.page_link(PAGE_COMPARE, label="Voir la comparaison")
    st.caption("5 graines par résultat · CPU uniquement · Exécuté dans Docker")

    items = "".join(f"<li>{m}</li>" for m in MARQUEE)
    html(f'<div class="ev-marquee" aria-label="Caractéristiques de l\'expérience"><div class="ev-track"><ul>{items}</ul>'
         f'<ul aria-hidden="true">{items}</ul></div></div>')

    compare = study("compare")
    s = summarize(compare) if len(compare) else None
    if s is not None and set(METHOD_COLOR) <= set(s.index):
        ratio = s.compute["Algorithme génétique"] / s.compute["Rétropropagation"]
        section("01 / Résultats", "La rétropropagation gagne. L'évolution apprend quand même.",
                f"La rétropropagation est la plus précise et demande environ {ratio:.0f}× moins de calcul. "
                "L'algorithme génétique s'en approche sans un seul gradient. La recherche aléatoire fait à peine "
                "mieux que le hasard.")
        st.write("")
        for col, name in zip(st.columns(3, gap="medium"), ["Rétropropagation", "Algorithme génétique", "Recherche aléatoire"]):
            r = s.loc[name]
            with col:
                stat_card(name, pct(r.test_acc), f"Précision en test · ±{pct(r.test_std)} · {sci(r.compute)} de calcul",
                          METHOD_COLOR[name])

    section("02 / Fonctionnement", "Quatre étapes, répétées.",
            "Chaque génération remplace la population par les enfants de ses meilleurs réseaux.")
    st.write("")
    steps = [
        ("Population", "Partir du hasard", "100 réseaux aux poids aléatoires. Chacun est un vecteur de 1 210 nombres."),
        ("Évaluation", "Noter chaque réseau", "On mesure l'erreur de chaque réseau sur les chiffres d'entraînement, en une seule passe groupée."),
        ("Sélection", "Choisir et croiser", "Des tournois désignent les parents. Chaque neurone caché de l'enfant vient entier de l'un d'eux."),
        ("Mutation", "Perturber et conserver", "Un petit bruit est ajouté à certains poids. Les deux meilleurs réseaux passent tels quels."),
    ]
    for i, (col, (cat, head, body)) in enumerate(zip(st.columns(4, gap="medium"), steps), start=1):
        with col:
            text_card(f"<b>{i:02d}</b><span>{cat}</span>", head, body)

    section("03 / Données", "Petites images, petit réseau.",
            f"1 797 chiffres de 8×8 pixels, répartis {len(splits.y_train)} / {len(splits.y_val)} / {len(splits.y_test)} "
            f"entre entraînement, validation et test. Le réseau relie 64 pixels à 10 chiffres via 16 neurones cachés : "
            f"{N_PARAMS:,} poids à trouver.".replace("1,210", "1 210"))
    st.write("")
    show_digits(splits.test_images[:20], [str(t) for t in splits.y_test[:20]])


def field_input(f, container):
    label, help_ = LABELS.get(f.name, f.name), HELP.get(f.name)
    if f.name == "crossover":
        return container.selectbox(label, CROSSOVERS, format_func=CROSSOVER_FR.get, help=help_)
    lo, hi = BOUNDS[f.name]
    if isinstance(f.default, int):
        return container.number_input(label, lo, hi, f.default, step=1, help=help_)
    return container.number_input(label, float(lo), float(hi), float(f.default), format="%.4f", help=help_)


def page_run():
    splits = get_splits()
    page_header("02 / Expérience", "Lancer une expérience", "Entraînez un réseau et regardez-le apprendre en direct.")
    settings, results = st.columns([1, 2], gap="large")

    with settings:
        html('<div class="ev-label">Méthode</div>')
        keys = list(METHODS)
        method = st.radio("Méthode", keys, format_func=METHOD_FR.get, captions=[METHOD_PLAIN[k] for k in keys],
                          label_visibility="collapsed")
        cfg_cls = METHODS[method][0]
        all_fields = fields(cfg_cls)
        with st.form("settings"):
            values = {f.name: field_input(f, st) for f in all_fields if f.name in BASIC[method]}
            with st.expander("Paramètres avancés"):
                values |= {f.name: field_input(f, st) for f in all_fields if f.name not in BASIC[method]}
            save = st.checkbox("Enregistrer cette exécution", value=True,
                               help="Stockée dans results/runs et listée dans Exécutions sauvegardées.")
            submitted = st.form_submit_button("Lancer l'entraînement", type="primary", use_container_width=True)
        st.caption("Restez sur cette page pendant l'entraînement : modifier un paramètre ou changer de page l'interrompt. "
                   "Par défaut, environ 1 s pour la rétropropagation et 5 s pour l'algorithme génétique.")

    with results:
        if submitted:
            try:
                cfg = cfg_cls(**values)
            except ValueError as e:
                st.error(f"Ces paramètres ne peuvent pas être lancés : {e}. Corrigez-les puis relancez.")
            else:
                live_run(method, cfg, splits, save)
                st.rerun()
        last = st.session_state.get("last")
        if last:
            show_result(last, splits)
        else:
            html("""<div class="ev-card" style="min-height:320px;justify-content:center">
                 <h3>Les résultats s'afficheront ici.</h3>
                 <p>Choisissez une méthode et lancez l'entraînement. Une barre de progression, l'erreur d'entraînement
                 et la précision de validation se mettent à jour en direct, puis le réseau entraîné lit 30 chiffres
                 inédits.</p></div>""")


def live_run(method: str, cfg, splits, save: bool):
    x_title = "époque" if method == "backprop" else "génération"
    total = cfg.epochs if method == "backprop" else cfg.generations
    st.subheader(f"Entraînement : {METHOD_FR[method]}")
    bar = st.progress(0.0, text="Démarrage")
    tiles = [c.empty() for c in st.columns(3)]
    c1, c2 = st.columns(2)
    loss_slot, acc_slot = c1.empty(), c2.empty()
    rows, last = [], [0.0]

    def show(row, final=False):
        rows.append(row)
        if not final and time.perf_counter() - last[0] < 0.4:
            return
        last[0] = time.perf_counter()
        bar.progress(min(row["step"] / total, 1.0), text=f"{x_title.capitalize()} {row['step']} sur {total}")
        tiles[0].metric("Précision validation", pct(row["val_acc"]))
        tiles[1].metric("Erreur d'entraînement", num(row["train_loss"], 3))
        tiles[2].metric("Temps écoulé", secs(row["time"]))
        loss, acc = progress_figs(pd.DataFrame(rows), x_title)
        loss_slot.plotly_chart(loss, use_container_width=True, key=f"live-loss-{len(rows)}-{final}")
        acc_slot.plotly_chart(acc, use_container_width=True, key=f"live-acc-{len(rows)}-{final}")

    out = new_run_dir(method, cfg.seed) if save else None
    history, final, best_vec = run(method, cfg, splits, callback=show, out_dir=out)
    st.session_state.last = dict(method=method, seed=cfg.seed, final=final, best_vec=best_vec, out=out,
                                 history=pd.DataFrame(history), x_title=x_title, fresh=True)


def show_result(last: dict, splits):
    if last.pop("fresh", False):
        st.toast("Entraînement terminé" + (" et enregistré." if last["out"] else "."))
    f = last["final"]
    st.subheader(f"Résultat : {METHOD_FR[last['method']]}")
    note(f"Lit {round(100 * f['test_acc'])} chiffres inédits sur 100.",
         f"{pct(f['test_acc'])} de précision en test, sur des images jamais utilisées pour l'entraînement "
         f"ni pour la sélection du modèle.")
    st.write("")
    c = st.columns(3)
    c[0].metric("Précision test", pct(f["test_acc"]))
    c[1].metric("Précision validation", pct(f["val_acc"]))
    c[2].metric("Durée d'entraînement", secs(f["time_s"]))
    st.caption(f"Graine {last['seed']} · {sci(f['total_compute'])} images traitées"
               + (f" · enregistré dans {last['out']}" if last["out"] else ""))
    loss, acc = progress_figs(last["history"], last["x_title"])
    c1, c2 = st.columns(2)
    with c1:
        chart(loss, last["history"], key="result-loss", how_to_read="Plus bas : moins d'erreurs sur les chiffres d'entraînement.")
    with c2:
        chart(acc, last["history"][["step", "val_acc", "compute"]], key="result-acc",
              how_to_read="Plus haut : mieux. Elle monte vite puis se stabilise.")

    pred, truth = predict(last["best_vec"], splits.X_test[:30]), splits.y_test[:30]
    st.subheader(f"{(pred == truth).sum()} chiffres de test sur 30 lus correctement")
    st.caption("Chaque titre est la réponse du réseau. Les erreurs indiquent le vrai chiffre entre parenthèses.")
    show_digits(splits.test_images[:30], [f"{p}" + ("" if p == t else f" (vrai {t})") for p, t in zip(pred, truth)])


def page_compare():
    page_header("03 / Comparaison", "Algorithme génétique, rétropropagation, recherche aléatoire",
                "Mêmes données, même réseau, paramètres par défaut, 5 exécutions chacun.")
    df = study("compare")
    expected = len(STUDIES["compare"]) * 5
    if len(df) < expected and missing_study("compare", len(df), expected):
        return
    s = summarize(df)
    if set(METHOD_COLOR) <= set(s.index):
        ga, bp, rs = s.loc["Algorithme génétique"], s.loc["Rétropropagation"], s.loc["Recherche aléatoire"]
        best = s.test_acc.idxmax()
        c = st.columns(3, gap="medium")
        with c[0]:
            stat_card("La plus précise", pct(s.test_acc[best]), best, METHOD_COLOR[best])
        with c[1]:
            stat_card("Calcul économisé par la rétropropagation", f"{ga.compute / bp.compute:.0f}×",
                      f"{sci(bp.compute)} contre {sci(ga.compute)} images", METHOD_COLOR["Rétropropagation"])
        with c[2]:
            stat_card("Gain de l'évolution sur le hasard", f"+{100 * (ga.test_acc - rs.test_acc):.0f} pts",
                      f"{pct(ga.test_acc)} contre {pct(rs.test_acc)} à calcul égal", METHOD_COLOR["Algorithme génétique"])
        st.write("")
    summary_table(s)
    st.write("")
    study_charts("compare", df, s, METHOD_COLOR)
    st.download_button("Télécharger les exécutions (CSV)", df.to_csv(index=False), "compare_runs.csv")


def page_studies():
    page_header("04 / Études", "Études de l'algorithme génétique",
                "Qu'est-ce qui fait mieux fonctionner l'évolution ? Chaque étude modifie un seul paramètre "
                "et garde les autres par défaut.")
    names = list(STUDY_INFO)
    picked = st.query_params.get("study", names[0])
    name = st.pills("Étude", names, default=picked if picked in names else names[0],
                    format_func=lambda s: STUDY_INFO[s][0], label_visibility="collapsed") or names[0]
    st.query_params["study"] = name  # deep link to the selected study
    st.write("")

    df = study(name)
    expected = len(STUDIES[name]) * 5
    section("Question", STUDY_INFO[name][1], first=True)
    st.write("")
    if len(df) < expected and missing_study(name, len(df), expected):
        return
    s = summarize(df)
    best = s.test_acc.idxmax()
    c = st.columns([1, 2], gap="medium")
    with c[0]:
        stat_card("Meilleur réglage", pct(s.test_acc[best]), best)
    with c[1]:
        text_card("<span>Fiabilité</span>", "Prudence avec les petits écarts.",
                  f"Les résultats varient d'environ {pct(s.test_std.mean())} d'une graine à l'autre : un écart plus "
                  "petit peut relever du hasard. Les paramètres ont été modifiés un par un ; leurs combinaisons "
                  "n'ont pas été testées.")
    st.write("")
    summary_table(s)
    st.write("")
    study_charts(name, df, s, SERIES)
    st.download_button("Télécharger les exécutions (CSV)", df.to_csv(index=False), f"{name}_runs.csv")


def page_runs():
    page_header("05 / Historique", "Exécutions sauvegardées",
                "Toutes les expériences enregistrées depuis la page Expérience ou la ligne de commande.")
    runs = load_runs(RESULTS / "runs")
    if runs.empty:
        note("Aucune exécution enregistrée.", "Lancez-en une depuis la page Expérience en cochant « Enregistrer cette exécution ».")
        st.write("")
        st.page_link(PAGE_RUN, label="Lancer une expérience")
        return
    runs = runs.sort_values("dir", ascending=False)
    runs["name"] = runs.dir.map(lambda d: Path(d).name)
    runs["method_label"] = runs.method.map(METHOD_FR)
    table = runs[["name", "method_label", "seed", "test_acc", "val_acc", "total_compute", "time_s"]].rename(columns={
        "name": "Exécution", "method_label": "Méthode", "seed": "Graine", "test_acc": "Précision test",
        "val_acc": "Précision validation", "total_compute": "Calcul", "time_s": "Durée"})
    st.dataframe(table.style.format({"Précision test": pct, "Précision validation": pct, "Calcul": sci, "Durée": secs}),
                 use_container_width=True, hide_index=True)
    st.download_button("Télécharger toutes les exécutions (CSV)",
                       runs.drop(columns=["name", "method_label"]).to_csv(index=False), "runs.csv")

    st.subheader("Examiner une exécution")
    pick = st.selectbox("Exécution", runs.name)
    r = runs[runs.name == pick].iloc[0]
    cfg_names = {f.name for f in fields(METHODS[r.method][0])}
    settings = {LABELS.get(k, k): getattr(v, "item", lambda: v)() for k, v in r.items() if k in cfg_names and pd.notna(v)}
    st.caption(" · ".join(f"{k} : {CROSSOVER_FR.get(v, v) if isinstance(v, str) else v}" for k, v in settings.items()))
    hist = history_of(r.dir)
    loss, acc = progress_figs(hist, "époque" if r.method == "backprop" else "génération")
    c1, c2 = st.columns(2)
    with c1:
        chart(loss, hist, key="run-loss", how_to_read="Plus bas : mieux.")
    with c2:
        chart(acc, hist[["step", "val_acc", "compute"]], key="run-acc", how_to_read="Plus haut : mieux.")


PAGE_OVERVIEW = st.Page(page_overview, title="Accueil", icon=":material/home:", default=True)
PAGE_RUN = st.Page(page_run, title="Expérience", icon=":material/play_circle:", url_path="run")
PAGE_COMPARE = st.Page(page_compare, title="Comparaison", icon=":material/compare_arrows:", url_path="compare")
PAGE_STUDIES = st.Page(page_studies, title="Études", icon=":material/science:", url_path="studies")
PAGE_RUNS = st.Page(page_runs, title="Historique", icon=":material/history:", url_path="runs")

with st.sidebar:
    st.caption("EvoMind AI. Un algorithme génétique et la rétropropagation, comparés sur des chiffres manuscrits.")
    with st.expander("Glossaire"):
        st.markdown(GLOSSARY)
st.navigation([PAGE_OVERVIEW, PAGE_RUN, PAGE_COMPARE, PAGE_STUDIES, PAGE_RUNS]).run()
