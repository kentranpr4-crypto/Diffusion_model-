"""The 3D lab viewer must show what the sampler and the simulator really produced."""
import json
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT.parent / "results/campaign_6989f29631/run/export/best.safetensors"
REPLAYS = ROOT / "docs/lab3d/replays.json"


@pytest.fixture(scope="module")
def gen():
    if not CKPT.exists():
        pytest.skip("trained generator not in this checkout")
    from raresimdiff.training.export import load_generator
    return load_generator(str(CKPT), "cpu")


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b if isinstance(a, str) else bool(np.isclose(a, b, atol=1e-6))


def test_trace_does_not_change_the_samples(gen):
    from raresimdiff.evaluation.export_replay import sample_with_trace
    from raresimdiff.generate import sample_candidates
    model, dcfg, norm, prior, _, _ = gen
    ref = sample_candidates(model, dcfg, norm, prior, 4, 0.6, 3, 5, ddim_steps=10, prefix="lab")
    got, trace, ts = sample_with_trace(gen, 4, 0.6, 3, 5, ddim_steps=10)
    assert len(ts) == trace.shape[0] == 11 and ts[0] > ts[-2] and ts[-1] == 0
    for a, b in zip(ref, got):
        assert _same(a.spec.to_dict(), b.spec.to_dict())


@pytest.mark.parametrize("event", [1, 2])
def test_recording_matches_a_plain_rollout(gen, event):
    from raresimdiff.evaluation.export_replay import record, sample_with_trace
    from raresimdiff.rl.env import ResidualScenarioEnv
    from raresimdiff.rl.pools import pool_from_specs
    from raresimdiff.simulation.mujoco_backend import MuJoCoBackend
    from raresimdiff.validation.pipeline import validate_candidates
    cands, _, _ = sample_with_trace(gen, event, 0.5, 4, 3, ddim_steps=10)
    spec = next(r.spec for r in validate_candidates(cands, MuJoCoBackend()) if r.accepted)
    env = ResidualScenarioEnv({"x": pool_from_specs([spec])}, {"x": 1.0}, seed=0)
    env.reset_with(spec, "t")
    done = False
    while not done:
        _, _, te, tr, _ = env.step(np.zeros(6, np.float32))
        done = te or tr
    met = env.backend.get_metrics()
    rec = record(spec)
    assert rec["success"] == bool(met["success"]) and rec["reason"] == met["termination_reason"]
    assert rec["end"] == pytest.approx(env.backend.t, abs=1e-3)
    n = len(rec["t"])
    assert all(len(rec[k]) == n for k in ("r", "o", "b", "f", "e", "c")) and np.all(np.diff(rec["t"]) > 0)


def test_published_replays_agree_with_the_demo_videos():
    """Same seed, same first valid sample, same outcome as the raw MuJoCo demo clips."""
    recs = {r["id"]: r for r in json.loads(REPLAYS.read_text())}
    assert len(recs) == 13 and sum(r["selected"] for r in recs.values()) == 1
    clips = json.loads((ROOT / "docs/media/demo_all_events.mp4.json").read_text())["clips"]
    assert len(clips) == 4
    for c in clips:
        r = recs[f"{c['event']}-085"]
        assert r["severity"] == pytest.approx(c["scenario"]["severity"], abs=1e-3)
        for who in ("baseline", "ppo"):
            assert {k: r["runs"][who][k] for k in ("success", "reason")} == c[who]
        for k, v in c["scenario"]["glob"].items():
            assert r["glob"][k] == pytest.approx(v, abs=1e-3)
