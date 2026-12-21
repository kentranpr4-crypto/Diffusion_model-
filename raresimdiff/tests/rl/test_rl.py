import json
from pathlib import Path
import numpy as np
import pytest
from raresimdiff.rl import pools as P
from raresimdiff.rl.env import ResidualScenarioEnv
from raresimdiff.rl.evaluate import boot_ci, boot_diff, evaluate, success_matrix, summarize
from raresimdiff.rl.ppo import PPOConfig, load_policy, train_ppo
from raresimdiff.rl.vec_env import SubprocVecEnv
from raresimdiff.simulation.controllers import ScriptedBaseline
from raresimdiff.simulation.mujoco_backend import MuJoCoBackend
from raresimdiff.simulation.rollout import run_episode


@pytest.fixture(scope="module")
def base(tiny_dataset):
    return P.pool_from_split(tiny_dataset, "train", max_n=80, seed=0)


def test_pool_roundtrip_and_split_loading(base, tmp_path):
    specs = P.specs_from_pool(base)
    again = P.pool_from_specs(specs)
    assert np.allclose(again["phys"], base["phys"], atol=1e-5) and (again["event"] == base["event"]).all()
    info = P.save_pool(base, tmp_path / "b.npz")
    assert info["n"] == P.pool_len(base) and P.pool_len(P.load_pool(tmp_path / "b.npz")) == info["n"]


def test_request_plan_deterministic_and_matched():
    a = P.request_plan(50, {"object_slip": 1, "moving_obstacle": 1}, 0.6, 1.0, 3)
    assert a == P.request_plan(50, {"object_slip": 1, "moving_obstacle": 1}, 0.6, 1.0, 3)
    assert all(0.6 <= s <= 1.0 for _, s in a)


def test_procedural_extra_pool_is_validated():
    reqs = P.request_plan(12, {"object_slip": 1, "moving_obstacle": 1, "perception_degradation": 1}, 0.6, 1.0, 1)
    pool, st = P.build_extra_pool("procedural", reqs, workers=1, base_seed=3, max_rounds=3)
    assert st["accepted"] == P.pool_len(pool) >= 10 and st["requested"] == 12
    assert (pool["severity"] > 0.3).mean() > 0.8


def test_zero_residual_reproduces_scripted_baseline(base):
    env = ResidualScenarioEnv({"b": base}, {"b": 1.0}, seed=0)
    for i in range(8):
        sp = P.spec_at(base, i)
        env.reset_with(sp)
        while True:
            _, _, te, tr, ep = env.step(np.zeros(6))
            if te or tr:
                break
        ref = run_episode(MuJoCoBackend(), sp, ScriptedBaseline())
        assert ep["success"] == ref.success and ep["reason"] == ref.termination_reason


def test_vec_env_deterministic(base):
    outs = []
    for _ in range(2):
        v = SubprocVecEnv({"b": base}, {"b": 1.0}, 2, 2, seed=5)
        o = v.reset()
        rng = np.random.default_rng(0)
        acc = [o]
        for _ in range(30):
            o, r, te, tr, final, eps = v.step(rng.uniform(-1, 1, (v.num_envs, 6)))
            acc.append(o)
        v.close()
        outs.append(np.stack(acc))
    assert np.array_equal(outs[0], outs[1])


def test_ppo_runs_checkpoints_and_resumes(base, tmp_path):
    cfg = PPOConfig(total_steps=4 * 64, n_workers=2, envs_per_worker=2, rollout_len=16, ckpt_every_updates=1, device="cpu")
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] == 2
    r1 = train_ppo(cfg, {"b": base}, {"b": 1.0}, seed=0, run_dir=tmp_path / "r", stop_flag=stop)
    assert r1["status"] == "interrupted" and (tmp_path / "r" / "last.pt").exists()
    r2 = train_ppo(cfg, {"b": base}, {"b": 1.0}, seed=0, run_dir=tmp_path / "r", resume=True)
    assert r2["status"] == "completed" and r2["global_step"] == 4 * 64
    agent, rms, c = load_policy(tmp_path / "r" / "final.pt")
    hist = [json.loads(l) for l in open(tmp_path / "r" / "train.jsonl")]
    assert [h["update"] for h in hist] == [1, 2, 3, 4]
    assert all(np.isfinite(h["value_loss"]) for h in hist)


def test_policy_evaluation_matches_baseline_and_bootstrap(base, tmp_path):
    ev = {k: v[:10] for k, v in base.items()}
    eps = evaluate(ev, None, workers=2)
    assert [e["index"] for e in eps] == list(range(10))
    for e, i in zip(eps, range(10)):
        assert e["success"] == run_episode(MuJoCoBackend(), P.spec_at(ev, i), ScriptedBaseline()).success
    s = summarize(eps)
    assert 0 <= s["task_completion_rate"] <= 1 and "success_by_severity_bin" in s
    M = success_matrix([eps, eps])
    m, lo, hi = boot_ci(M, 200)
    assert lo <= m <= hi
    d = boot_diff(M, M, 200)
    assert d[0] == 0.0
    ones, zeros = np.ones((3, 20)), np.zeros((2, 20))
    assert boot_diff(ones, zeros, 200)[:3] == (1.0, 1.0, 1.0)


def test_campaign_smoke_end_to_end(tiny_dataset, cfg_dir, tmp_path):
    from raresimdiff import campaign
    args = ["--config-dir", cfg_dir, "--data-dir", str(tiny_dataset), "--runs-root", str(tmp_path / "runs"),
            "--root", str(tmp_path / "camp"), "--allow-cpu", "--smoke"]
    campaign.main(args)
    camps = [p for p in (tmp_path / "camp").iterdir() if p.is_dir()]
    assert len(camps) == 1
    c = camps[0]
    assert (c / "COMPLETED").exists() and (c / "REPORT.md").exists() and (c / "CV_SUMMARY.md").exists()
    rep = json.loads((c / "REPORT.json").read_text())
    assert {"scripted_baseline", "base_only", "procedural", "diffusion"} <= set(rep["arms"])
    with pytest.raises(SystemExit) as e:
        campaign.main(args)
    assert e.value.code == 3


def test_demo_rollout_matches_baseline_without_rendering(base):
    from raresimdiff.evaluation.demo_video import pick_scenario, rollout
    for i in range(4):
        sp = P.spec_at(base, i)
        frames, ok, reason = rollout(sp, None, render=False)
        ref = run_episode(MuJoCoBackend(), sp, ScriptedBaseline())
        assert frames == [] and ok == ref.success and reason == ref.termination_reason
    spec, how = pick_scenario([P.spec_at(base, 0)], None, "first")
    assert how == "first valid sample" and spec.scenario_id == str(base["scenario_ids"][0])
