// UI language: French. Saved results keep English labels on disk; they are translated for display only.

export const num = (x, d = 1) => (x == null || Number.isNaN(x) ? "–" : x.toFixed(d).replace(".", ","));
export const pct = (x, d = 1) => (x == null ? "–" : `${num(100 * x, d)} %`);
export const secs = (x) => `${num(x)} s`;
const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
export const sci = (x) => {
  if (!x) return "0";
  const e = Math.floor(Math.log10(Math.abs(x)));
  return `${num(x / 10 ** e)} × 10${String(e).replace(/./g, (c) => SUP[c])}`;
};
export const int = (x) => String(Math.round(x)).replace(/\B(?=(\d{3})+(?!\d))/g, "\u00a0");
export const compact = (x) => {
  if (x >= 1e9) return `${num(x / 1e9, 0)} G`;
  if (x >= 1e6) return `${num(x / 1e6, 0)} M`;
  if (x >= 1e3) return `${num(x / 1e3, 0)} k`;
  return String(x);
};

export const METHODS = ["ga", "random", "backprop"];
export const METHOD = {
  ga: { label: "Algorithme génétique", short: "Génétique", color: "var(--c-ga)", dash: "",
    plain: "Une population de réseaux évolue : on garde les meilleurs, on les croise, on les mute, on recommence." },
  backprop: { label: "Rétropropagation", short: "Rétroprop.", color: "var(--c-bp)", dash: "",
    plain: "Suivre le gradient de l'erreur, un mini-lot à la fois." },
  random: { label: "Recherche aléatoire", short: "Aléatoire", color: "var(--c-rs)", dash: "4 3",
    plain: "Tirer des réseaux au hasard et garder le meilleur. La référence sans apprentissage." },
};
export const VARIANT_METHOD = { "Genetic Algorithm": "ga", "Random search": "random", Backpropagation: "backprop" };
export const SERIES = ["var(--c-1)", "var(--c-2)", "var(--c-3)", "var(--c-4)"];
export const DASHES = ["", "6 4", "2 4", "10 4 2 4"]; // second channel so series never differ by hue alone

export const CROSSOVER = { neuron: "par neurone", one_point: "en un point", none: "aucun" };

export function variantLabel(v) {
  const m = VARIANT_METHOD[v];
  if (m) return METHOD[m].label;
  return [[".", ","], ["crossover=", ""], ["neuron", "par neurone"], ["one_point", "en un point"], ["none", "aucun"],
    ["pop=", "pop. "], ["gens=", "gén. "], ["rate=", "taux "], ["sigma", "σ"], ["fixed", "fixe"], ["->", "→"],
    ["p_cx=", "p = "]].reduce((s, [a, b]) => s.split(a).join(b), v);
}

export const LABELS = {
  pop_size: "Taille de la population", generations: "Générations", tournament_size: "Taille du tournoi",
  n_elite: "Élites", crossover: "Croisement", crossover_prob: "Probabilité de croisement",
  mutation_rate: "Taux de mutation", sigma_start: "Amplitude σ, début", sigma_end: "Amplitude σ, fin",
  seed: "Graine", epochs: "Époques max.", lr: "Taux d'apprentissage", batch_size: "Taille de lot",
  patience: "Patience",
};
export const HELP = {
  pop_size: "Nombre de réseaux dans chaque génération.",
  generations: "Cycles sélection, croisement, mutation. Plus de cycles coûtent plus et donnent souvent un meilleur score.",
  tournament_size: "Réseaux en compétition pour devenir parent. Plus grand : seuls les plus forts se reproduisent.",
  n_elite: "Meilleurs réseaux recopiés tels quels dans la génération suivante. Doit être inférieur à la population.",
  crossover: "Par neurone : chaque neurone caché vient entier d'un parent. En un point : on coupe la liste des poids une fois. Aucun : mutation seule.",
  crossover_prob: "Probabilité qu'un enfant croise deux parents au lieu d'en copier un.",
  mutation_rate: "Probabilité que chaque poids reçoive un bruit aléatoire.",
  sigma_start: "Amplitude du bruit à la première génération.",
  sigma_end: "Amplitude du bruit à la dernière génération.",
  seed: "Même graine et mêmes paramètres : même résultat.",
  epochs: "Passages sur les données. L'entraînement s'arrête plus tôt si la validation ne progresse plus.",
  lr: "Taille de chaque pas de gradient.",
  batch_size: "Images d'entraînement par pas de gradient.",
  patience: "Époques sans amélioration en validation avant l'arrêt anticipé.",
};
export const BOUNDS = { // enforced at the field, so most mistakes cannot be submitted
  pop_size: [2, 1000], generations: [1, 5000], tournament_size: [1, 1000], n_elite: [0, 999],
  crossover_prob: [0, 1], mutation_rate: [0, 1], sigma_start: [0.001, 5], sigma_end: [0.001, 5],
  seed: [0, 2 ** 31 - 1], epochs: [1, 1000], lr: [0.0001, 1], batch_size: [1, 1077], patience: [1, 1000],
};
export const BASIC = { ga: ["pop_size", "generations", "crossover", "seed"], random: ["pop_size", "generations", "seed"],
  backprop: ["epochs", "lr", "seed"] };

export const STUDY = {
  crossover: ["Type de croisement", "Croiser des neurones entiers bat-il la coupe de la liste des poids, ou l'absence de croisement ?"],
  population: ["Population", "À calcul égal, vaut-il mieux une petite population longtemps ou une grande peu de temps ?"],
  mutation_rate: ["Taux de mutation", "À quelle fréquence faut-il muter un poids ?"],
  mutation_sigma: ["Amplitude σ", "Les mutations doivent-elles diminuer au fil du temps ou garder la même taille ?"],
  crossover_prob: ["Prob. de croisement", "À quelle fréquence les enfants doivent-ils croiser deux parents ?"],
  generations: ["Générations", "Combien apporte un temps de recherche plus long ?"],
};

export const GLOSSARY = [
  ["Précision", "Part des chiffres correctement classés. La précision en test porte sur des chiffres jamais vus à l'entraînement."],
  ["Validation", "Chiffres servant à choisir le meilleur modèle pendant l'entraînement. Le test est réservé au score final."],
  ["Calcul", "Nombre d'images passées dans le réseau. L'unité commune pour comparer les méthodes."],
  ["Génération", "Un cycle d'évolution : sélection, croisement, mutation."],
  ["Époque", "Un passage de la rétropropagation sur toutes les données d'entraînement."],
  ["Graine", "Point de départ de l'aléatoire. Chaque résultat publié est la moyenne de 5 graines."],
  ["Élitisme", "Les meilleurs réseaux passent tels quels à la génération suivante : le meilleur score ne recule jamais."],
];

export function toCSV(rows) {
  if (!rows.length) return "";
  const keys = Object.keys(rows[0]);
  const esc = (v) => (v == null ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  return [keys.join(","), ...rows.map((r) => keys.map((k) => esc(typeof r[k] === "object" ? JSON.stringify(r[k]) : r[k])).join(","))].join("\n");
}

export function download(name, text) {
  const a = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(new Blob([text], { type: "text/csv" })), download: name,
  });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
