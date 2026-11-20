"""Run one experiment (one method, one or more seeds) and save it to results/.

    python -m src.run_experiment ga --seeds 0 1 2 --pop_size 50
    python -m src.run_experiment backprop --lr 0.01
    python -m src.run_experiment random
"""
import argparse
import json
from dataclasses import asdict, fields, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.backprop import BPConfig, run_backprop
from src.data import Splits, load_splits
from src.ga import GAConfig, run_ga
from src.model import N_PARAMS, predict
from src.random_search import RSConfig, run_random_search

METHODS = {
    "ga": (GAConfig, run_ga),
    "random": (RSConfig, run_random_search),
    "backprop": (BPConfig, run_backprop),
}
METHOD_LABELS = {"ga": "Genetic Algorithm", "random": "Random search", "backprop": "Backpropagation"}
SPLIT_SEED = 0  # one fixed data split for every method and trial; trial seeds vary only the optimizer
RESULTS = Path("results")


def run(method: str, cfg, splits: Splits, callback=None, out_dir: Path | None = None, tags: dict | None = None):
    """Train with one method; return (history, final metrics, best weight vector). Saves to out_dir if given."""
    history, best_vec = METHODS[method][1](cfg, splits, callback)
    acc = lambda X, y: float((predict(best_vec, X) == y).mean())
    final = {
        "test_acc": acc(splits.X_test, splits.y_test),  # the only place the test set is touched
        "val_acc": acc(splits.X_val, splits.y_val),
        "train_acc": acc(splits.X_train, splits.y_train),
        "total_compute": history[-1]["compute"],
        "time_s": history[-1]["time"],
        "steps": history[-1]["step"],
        "n_params": N_PARAMS,
    }
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        config = {"method": method, "split_seed": SPLIT_SEED, **asdict(cfg), **(tags or {})}
        (out_dir / "config.json").write_text(json.dumps(config, indent=2))
        (out_dir / "final.json").write_text(json.dumps(final, indent=2))
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    return history, final, best_vec


def new_run_dir(method: str, seed: int) -> Path:
    return RESULTS / "runs" / f"{method}_{datetime.now():%Y%m%d-%H%M%S-%f}_seed{seed}"


def load_runs(root: Path = RESULTS) -> pd.DataFrame:
    """One row per saved run: config + final metrics + run directory."""
    rows = [
        {**json.loads((d / "config.json").read_text()), **json.loads((d / "final.json").read_text()), "dir": str(d)}
        for d in sorted(p.parent for p in root.rglob("final.json"))
    ]
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="method", required=True)
    for name, (cfg_cls, _) in METHODS.items():
        p = sub.add_parser(name)
        p.add_argument("--seeds", type=int, nargs="+", default=[0])
        for f in fields(cfg_cls):
            if f.name != "seed":
                p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    args = vars(parser.parse_args())
    method, seeds = args.pop("method"), args.pop("seeds")

    splits = load_splits(SPLIT_SEED)
    tests = []
    for seed in seeds:
        cfg = replace(METHODS[method][0](**args), seed=seed)
        out = new_run_dir(method, seed)
        _, final, _ = run(method, cfg, splits, out_dir=out)
        tests.append(final["test_acc"])
        print(f"seed {seed}: test_acc={final['test_acc']:.3f} val_acc={final['val_acc']:.3f} "
              f"compute={final['total_compute']:.3g} time={final['time_s']:.1f}s -> {out}")
    if len(seeds) > 1:
        print(f"mean test_acc={np.mean(tests):.3f} ± {np.std(tests):.3f}")


if __name__ == "__main__":
    main()
