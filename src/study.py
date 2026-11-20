"""Run the comparison and one-variable-at-a-time studies (5 seeds each) into results/studies/.

    python -m src.study                 # every study
    python -m src.study compare crossover

Run folders are deterministic (results/studies/<study>/<variant>_seed<k>), so re-running overwrites.
"""
import re
import sys
from dataclasses import replace

import pandas as pd

from src.data import load_splits
from src.run_experiment import METHODS, RESULTS, SPLIT_SEED, load_runs, run

SEEDS = range(5)
BUDGET = 100 * 300  # individual evaluations, held constant in the population study

# study -> [(method, variant label, config overrides)]; every other setting stays at its default.
STUDIES = {
    "compare": [("ga", "Genetic Algorithm", {}), ("random", "Random search", {}), ("backprop", "Backpropagation", {})],
    "crossover": [("ga", f"crossover={c}", {"crossover": c}) for c in ("neuron", "one_point", "none")],
    "population": [("ga", f"pop={p}, gens={BUDGET // p}", {"pop_size": p, "generations": BUDGET // p})
                   for p in (25, 50, 100, 200)],
    "mutation_rate": [("ga", f"rate={r}", {"mutation_rate": r}) for r in (0.01, 0.05, 0.2)],
    "mutation_sigma": [("ga", "sigma 0.1 fixed", {"sigma_end": 0.1}), ("ga", "sigma 0.1 -> 0.01", {}),
                       ("ga", "sigma 0.03 fixed", {"sigma_start": 0.03, "sigma_end": 0.03})],
    "crossover_prob": [("ga", f"p_cx={p}", {"crossover_prob": p}) for p in (0.0, 0.3, 0.7, 1.0)],
    "generations": [("ga", f"gens={g}", {"generations": g}) for g in (100, 300, 1000)],
}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and std per variant (in category order when variant is categorical)."""
    g = df.groupby("variant", sort=False, observed=True)
    return pd.DataFrame({
        "test_acc": g.test_acc.mean(), "test_std": g.test_acc.std(), "val_acc": g.val_acc.mean(),
        "compute": g.total_compute.mean(), "time_s": g.time_s.mean(), "seeds": g.size(),
    })


def run_study(name: str, splits) -> None:
    for method, variant, overrides in STUDIES[name]:
        for seed in SEEDS:
            cfg = METHODS[method][0](**overrides, seed=seed)
            out = RESULTS / "studies" / name / f"{re.sub(r'[^a-z0-9]+', '_', variant.lower())}_seed{seed}"
            run(method, cfg, splits, out_dir=out, tags={"study": name, "variant": variant})
            print(f"  {variant:22s} seed {seed} done", flush=True)
    print(summarize(load_study(name)).to_string(float_format=lambda x: f"{x:.4g}"))


def load_study(name: str) -> pd.DataFrame:
    """Saved runs of one study, with variants in their declared order."""
    df = load_runs(RESULTS / "studies" / name)
    if df.empty:
        return df
    df["variant"] = pd.Categorical(df.variant, [v for _, v, _ in STUDIES[name]], ordered=True)
    return df.sort_values(["variant", "seed"])


def main() -> None:
    names = sys.argv[1:] or list(STUDIES)
    unknown = set(names) - set(STUDIES)
    if unknown:
        sys.exit(f"Unknown studies {sorted(unknown)}; choose from {list(STUDIES)}")
    splits = load_splits(SPLIT_SEED)
    for name in names:
        print(f"== {name}", flush=True)
        run_study(name, splits)


if __name__ == "__main__":
    main()
