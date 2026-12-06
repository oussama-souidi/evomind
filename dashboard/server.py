"""EvoMind AI web server: JSON API + live training stream + the built React frontend.

    docker compose up            ->  http://localhost:8501
    python -m dashboard.server   (frontend dev: `npm run dev` in frontend/, which proxies /api here)

Standard library only. The server calls src/ functions and reads results/; it contains no training logic.
"""
import json
import math
import mimetypes
import os
import re
import threading
import time
from dataclasses import fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlparse

import numpy as np
import pandas as pd
import torch

from src.data import load_splits
from src.backprop import BPConfig, run_backprop
from src.ga import CROSSOVERS, GAConfig, crossover, mutate, run_ga, sigma_at, tournament_select
from src.model import N_PARAMS, NEURON_GROUP, evaluate_population, predict
from src.run_experiment import METHODS, RESULTS, SPLIT_SEED, load_runs, new_run_dir, run
from src.study import SEEDS, STUDIES, load_study, run_study, summarize

WEB = Path(os.environ.get("WEB_DIR", Path(__file__).resolve().parent.parent / "frontend" / "dist"))
SPLITS = load_splits(SPLIT_SEED)
N_PREDICT = 30
CURVE_POINTS = 160  # study curves are downsampled; the whole history is only sent for a single run
STREAM_EVERY = 0.08  # seconds between live progress events
NAME = re.compile(r"^[\w.-]+$")
study_lock = threading.Lock()
inside_lock = threading.Lock()
inside_cache: dict = {}
SNAPSHOTS = (0, 5, 10, 20, 40, 70, 100, 150, 200, 300)  # generations at which the best network is kept


class ClientGone(Exception):
    pass


def clean(o):
    """JSON-safe: numpy scalars -> python, NaN -> null."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def history(run_dir) -> pd.DataFrame:
    return pd.read_csv(Path(run_dir) / "history.csv")


def downsample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(df) <= n:
        return df
    idx = sorted({round(i * (len(df) - 1) / (n - 1)) for i in range(n)})
    return df.iloc[idx]


# ---------------------------------------------------------------- API handlers
def api_meta():
    return {
        "n_params": N_PARAMS,
        "split": {"train": len(SPLITS.y_train), "val": len(SPLITS.y_val), "test": len(SPLITS.y_test)},
        "samples": {"images": SPLITS.test_images[:20].astype(int).tolist(), "labels": SPLITS.y_test[:20].tolist()},
        "methods": {m: [{"name": f.name, "default": f.default, "type": type(f.default).__name__} for f in fields(cls)]
                    for m, (cls, _) in METHODS.items()},
        "studies": {name: {"variants": [v for _, v, _ in spec], "expected": len(spec) * len(SEEDS)}
                    for name, spec in STUDIES.items()},
    }


def api_study(name: str):
    if name not in STUDIES:
        return 404, {"error": f"Étude inconnue : {name}"}
    df = load_study(name)
    out = {"name": name, "expected": len(STUDIES[name]) * len(SEEDS), "variants": [v for _, v, _ in STUDIES[name]],
           "runs": [], "summary": []}
    if df.empty:
        return 200, out
    for r in df.itertuples():
        h = downsample(history(r.dir), CURVE_POINTS)
        out["runs"].append({"variant": r.variant, "seed": r.seed, "test_acc": r.test_acc, "val_acc": r.val_acc,
                            "total_compute": r.total_compute, "time_s": r.time_s,
                            "curve": h[["step", "compute", "val_acc"]].values.tolist()})
    out["summary"] = summarize(df).reset_index().to_dict("records")
    return 200, out


def api_run_study(name: str):
    if name not in STUDIES:
        return 404, {"error": f"Étude inconnue : {name}"}
    if not study_lock.acquire(blocking=False):
        return 409, {"error": "Une étude est déjà en cours."}
    try:
        run_study(name, SPLITS)
    finally:
        study_lock.release()
    return api_study(name)


def api_runs():
    runs = load_runs(RESULTS / "runs")
    if runs.empty:
        return 200, []
    rows = []
    runs["stamp"] = runs.dir.str.extract(r"_(\d{8}-\d{6}-\d+)_", expand=False).fillna("")  # newest first
    for r in runs.sort_values("stamp", ascending=False).to_dict("records"):
        cfg = {f.name: r[f.name] for f in fields(METHODS[r["method"]][0]) if f.name in r and pd.notna(r[f.name])}
        rows.append({"name": Path(r["dir"]).name, "method": r["method"], "seed": r["seed"], "test_acc": r["test_acc"],
                     "val_acc": r["val_acc"], "train_acc": r.get("train_acc"), "total_compute": r["total_compute"],
                     "time_s": r["time_s"], "steps": r.get("steps"), "config": cfg})
    return 200, rows


def api_run_history(name: str):
    d = RESULTS / "runs" / name
    if not NAME.match(name) or not (d / "history.csv").is_file():
        return 404, {"error": "Exécution introuvable."}
    return 200, history(d).to_dict("records")


def net(vec) -> dict:
    """Weight vector -> its layers, in parameters_to_vector order (W1 16×64, b1, W2 10×16, b2), 4 decimals."""
    v = np.round(np.asarray(vec, dtype=float), 4)
    return {"W1": v[:1024].reshape(16, 64).tolist(), "b1": v[1024:1040].tolist(),
            "W2": v[1040:1200].reshape(10, 16).tolist(), "b2": v[1200:].tolist()}


def scores(vecs) -> list[dict]:
    pop = np.stack(vecs).astype(np.float32)
    tl, ta = evaluate_population(pop, torch.from_numpy(SPLITS.X_train), torch.from_numpy(SPLITS.y_train))
    _, va = evaluate_population(pop, torch.from_numpy(SPLITS.X_val), torch.from_numpy(SPLITS.y_val))
    return [{"loss": float(l), "train_acc": float(a), "val_acc": float(v)} for l, a, v in zip(tl, ta, va)]


def evolve(seed: int, kind: str):
    """One real GA run (default settings): best network at SNAPSHOTS, and the populations at those generations."""
    key = (seed, kind)
    with inside_lock:
        if key not in inside_cache:
            cfg = GAConfig(seed=seed, crossover=kind)
            kept = {}

            def watch(gen, pop, loss):
                if gen in SNAPSHOTS:
                    kept[gen] = (pop.copy(), loss.copy())
            run_ga(cfg, SPLITS, watch=watch)
            _, bp_vec = run_backprop(BPConfig(seed=seed), SPLITS)  # the same network trained by gradient, for contrast
            if len(inside_cache) >= 6:
                inside_cache.pop(next(iter(inside_cache)))
            inside_cache[key] = (cfg, kept, bp_vec)
        return inside_cache[key]


def api_inside(query: dict):
    """The GA seen from inside: how the best network changes, and one real crossover + mutation at a chosen generation."""
    try:
        seed = int(query.get("seed", 0))
        kind = query.get("crossover", "neuron")
        gen = int(query.get("gen", 100))
    except ValueError:
        return 400, {"error": "paramètres invalides"}
    if kind not in CROSSOVERS or not 0 <= seed <= 99 or gen not in SNAPSHOTS[1:-1]:
        return 400, {"error": f"crossover parmi {CROSSOVERS}, graine 0–99, génération parmi {SNAPSHOTS[1:-1]}"}
    cfg, kept, bp_vec = evolve(seed, kind)

    best = [kept[g][0][int(kept[g][1].argmin())] for g in SNAPSHOTS]

    def behaviour(v):
        """What the network answers: 30 fixed test digits, and accuracy per digit class on validation."""
        pv = predict(v, SPLITS.X_val)
        return {"pred": predict(v, SPLITS.X_test[:N_PREDICT]).tolist(),
                "per_class": [float((pv[SPLITS.y_val == k] == k).mean()) for k in range(10)]}
    timeline = [{"gen": g, **sc, **behaviour(v), "net": net(v)} for g, v, sc in zip(SNAPSHOTS, best, scores(best))]

    # One reproduction step at `gen`, with the GA's own operators. Crossover is forced (prob 1) so it is visible.
    pop, loss = kept[gen]
    rng = np.random.default_rng(seed * 1000 + gen)
    ia = int(tournament_select(rng, -loss, 1, cfg.tournament_size)[0])
    ib = ia
    while ib == ia:
        ib = int(tournament_select(rng, -loss, 1, cfg.tournament_size)[0])
    a, b = pop[ia], pop[ib]
    child = crossover(rng, a[None], b[None], kind, 1.0)[0]
    sigma = sigma_at(cfg, gen + 1)
    mutant = mutate(rng, child[None], cfg.mutation_rate, sigma)[0]
    # Where the parents carry the same gene (shared ancestry), origin says "s": it can't tell them apart.
    origin = np.where(a == b, "s", np.where(child == a, "a", "b"))

    def group_origin(j):
        o = set(origin[NEURON_GROUP == j]) - {"s"}
        return "s" if not o else o.pop() if len(o) == 1 else "mix"
    groups = [group_origin(j) for j in range(16)]
    mask = mutant != child
    rank = loss.argsort().argsort()
    sc = scores([a, b, child, mutant, bp_vec])
    return 200, {
        "seed": seed, "crossover": kind, "gen": gen, "snapshots": list(SNAPSHOTS), "timeline": timeline,
        "digits": {"images": SPLITS.test_images[:N_PREDICT].astype(int).tolist(), "truth": SPLITS.y_test[:N_PREDICT].tolist()},
        "backprop_behaviour": behaviour(bp_vec),
        "population": len(pop), "tournament": cfg.tournament_size, "mutation_rate": cfg.mutation_rate, "sigma": sigma,
        "backprop": {**sc[4], "net": net(bp_vec)},
        "parents": [{"rank": int(rank[ia]) + 1, **sc[0], "net": net(a)}, {"rank": int(rank[ib]) + 1, **sc[1], "net": net(b)}],
        "child": {**sc[2], "net": net(child), "origin": "".join(origin), "groups": groups},
        "mutant": {**sc[3], "net": net(mutant), "mutated": np.flatnonzero(mask).tolist(),
                   "delta_max": float(np.abs(mutant - child).max()) if mask.any() else 0.0},
    }


def build_config(body: dict):
    """Validate a training request. Returns (method, cfg, save) or raises ValueError with a readable message."""
    method = body.get("method")
    if method not in METHODS:
        raise ValueError(f"méthode inconnue : {method!r}")
    cls = METHODS[method][0]
    given, values = body.get("config") or {}, {}
    for f in fields(cls):
        if f.name not in given:
            continue
        try:
            values[f.name] = type(f.default)(given[f.name])
        except (TypeError, ValueError):
            raise ValueError(f"{f.name} doit être de type {type(f.default).__name__}") from None
    return method, cls(**values), bool(body.get("save", False))


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # noqa: A002 - base class name
        if not self.path.startswith("/api/") or "train" in self.path:
            return
        super().log_message(format, *args)

    def send_json(self, status: int, data):
        body = json.dumps(clean(data), ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            raise ValueError("requête trop grande")
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            raise ValueError("JSON invalide") from None
        if not isinstance(data, dict):
            raise ValueError("objet JSON attendu")
        return data

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/meta":
                return self.send_json(200, api_meta())
            if path == "/api/inside":
                return self.send_json(*api_inside(dict(parse_qsl(urlparse(self.path).query))))
            if path == "/api/runs":
                return self.send_json(*api_runs())
            if m := re.fullmatch(r"/api/runs/([^/]+)", path):
                return self.send_json(*api_run_history(m[1]))
            if m := re.fullmatch(r"/api/studies/([^/]+)", path):
                return self.send_json(*api_study(m[1]))
            if path.startswith("/api/"):
                return self.send_json(404, {"error": "Route inconnue."})
        except Exception as e:  # noqa: BLE001 - report, don't kill the thread silently
            return self.send_json(500, {"error": str(e)})
        self.serve_static(path)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/train":
                return self.train(self.read_json())
            if m := re.fullmatch(r"/api/studies/([^/]+)/run", path):
                return self.send_json(*api_run_study(m[1]))
            return self.send_json(404, {"error": "Route inconnue."})
        except ValueError as e:
            return self.send_json(400, {"error": str(e)})

    def serve_static(self, path: str):
        target = (WEB / path.lstrip("/")).resolve()
        if not target.is_file() or WEB.resolve() not in target.parents:
            target = WEB / "index.html"  # SPA fallback
        if not target.is_file():
            return self.send_json(503, {"error": "Frontend non construit : lancez `npm run build` dans frontend/."})
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        hashed = "/assets/" in path
        self.send_header("Cache-Control", "public, max-age=31536000, immutable" if hashed else "no-cache")
        self.end_headers()
        self.wfile.write(body)

    # Live training: server-sent events over a POST response (the client reads it with fetch).
    def train(self, body: dict):
        method, cfg, save = build_config(body)  # ValueError -> 400 with the message, before streaming starts
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def emit(event: str, data):
            try:
                self.wfile.write(f"event: {event}\ndata: {json.dumps(clean(data))}\n\n".encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError) as e:
                raise ClientGone from e

        total = cfg.epochs if method == "backprop" else cfg.generations
        last = [0.0]

        def progress(row):
            if time.perf_counter() - last[0] >= STREAM_EVERY or row["step"] >= total:
                last[0] = time.perf_counter()
                emit("progress", {**row, "total": total})

        emit("start", {"method": method, "total": total})
        out = new_run_dir(method, cfg.seed) if save else None
        try:
            hist, final, best_vec = run(method, cfg, SPLITS, callback=progress, out_dir=out)
            pred = predict(best_vec, SPLITS.X_test[:N_PREDICT])
            emit("done", {"method": method, "seed": cfg.seed, "final": final, "history": hist,
                          "out": str(out) if out else None,
                          "predictions": {"images": SPLITS.test_images[:N_PREDICT].astype(int).tolist(),
                                          "pred": pred.tolist(), "truth": SPLITS.y_test[:N_PREDICT].tolist()}})
        except ClientGone:
            pass  # the user left the page; the run stops with the connection
        except Exception as e:  # noqa: BLE001
            try:
                emit("error", {"error": str(e)})
            except ClientGone:
                pass


def make_server(host: str = "0.0.0.0", port: int = 8501) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main():
    port = int(os.environ.get("PORT", 8501))
    print(f"EvoMind AI  ->  http://localhost:{port}", flush=True)
    make_server(port=port).serve_forever()


if __name__ == "__main__":
    main()
