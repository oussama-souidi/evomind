import json
import threading
import urllib.error
import urllib.request

import pytest

from dashboard.server import make_server


@pytest.fixture(scope="module")
def base():
    server = make_server("127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=60) as r:
        return r.status, json.loads(r.read())


def post(base, path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=120)


def events(resp) -> list[tuple[str, dict]]:
    out = []
    for chunk in resp.read().decode().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in chunk.splitlines() if ": " in line)
        if "event" in lines:
            out.append((lines["event"], json.loads(lines["data"])))
    return out


@pytest.mark.parametrize("path", ["/api/meta", "/api/runs", "/api/studies/compare", "/api/studies/crossover"])
def test_every_endpoint_responds(base, path):
    status, data = get(base, path)
    assert status == 200 and data is not None


def test_meta_describes_methods_and_data(base):
    _, meta = get(base, "/api/meta")
    assert meta["n_params"] == 1210
    assert meta["split"] == {"train": 1077, "val": 360, "test": 360}
    assert {f["name"] for f in meta["methods"]["ga"]} >= {"pop_size", "generations", "n_elite", "crossover"}
    assert len(meta["samples"]["images"]) == 20


def test_unknown_study_and_run_are_404(base):
    for path in ("/api/studies/nope", "/api/runs/..%2F..%2Fetc"):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(base, path)
        assert e.value.code == 404


def test_train_streams_a_small_ga(base):
    resp = post(base, "/api/train", {"method": "ga", "config": {"pop_size": 10, "generations": 3}, "save": False})
    evs = events(resp)
    kinds = [k for k, _ in evs]
    assert kinds[0] == "start" and kinds[-1] == "done" and "progress" in kinds
    done = evs[-1][1]
    assert done["method"] == "ga" and done["out"] is None
    assert 0 <= done["final"]["test_acc"] <= 1
    assert len(done["predictions"]["pred"]) == 30
    assert len(done["history"]) == 4  # generation 0 + 3


def test_train_rejects_invalid_settings_with_a_message(base):
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base, "/api/train", {"method": "ga", "config": {"pop_size": 5, "n_elite": 5}})
    assert e.value.code == 400
    assert "n_elite" in json.loads(e.value.read())["error"]


def test_train_rejects_unknown_method_and_bad_types(base):
    for body in ({"method": "magic"}, {"method": "ga", "config": {"pop_size": "lots"}}):
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base, "/api/train", body)
        assert e.value.code == 400


def test_inside_shows_real_crossover_and_mutation(base):
    status, d = get(base, "/api/inside?seed=0&crossover=neuron&gen=100")
    assert status == 200
    assert [t["gen"] for t in d["timeline"]] == d["snapshots"]
    assert len(d["timeline"][0]["net"]["W1"]) == 16 and len(d["timeline"][0]["net"]["W1"][0]) == 64
    # neuron-level crossover: every hidden neuron comes whole from one parent (or is identical in both)
    assert set(d["child"]["groups"]) <= {"a", "b", "s"}
    assert len(d["child"]["origin"]) == 1210
    assert 0 < len(d["mutant"]["mutated"]) < 1210
    assert 0 <= d["backprop"]["val_acc"] <= 1


def test_inside_rejects_bad_parameters(base):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(base, "/api/inside?gen=7")
    assert e.value.code == 400
