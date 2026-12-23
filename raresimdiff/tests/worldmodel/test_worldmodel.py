"""World model: data alignment, model maths, step skipping, physics audit and the complete pipeline on a tiny network (CPU)."""
import copy
from pathlib import Path
import numpy as np
import pytest
import torch

from raresimdiff.worldmodel import audit, data
from raresimdiff.worldmodel.cache import CacheConfig, StepSkipper
from raresimdiff.worldmodel.check_alignment import check
from raresimdiff.worldmodel.flow import FlowConfig, noise_levels, rollout, training_loss
from raresimdiff.worldmodel.geometry import at_height, camera_matrices, fit_robot, hidden_by_table, project, rays, robot_keypoints
from raresimdiff.worldmodel.model import CausalVideoDiT, WMConfig, count_params

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "tests" / "assets" / "worldmodel_sample"      # 10 clips of the real dataset, rendered


@pytest.fixture(scope="module")
def sample():
    d = {s: (data.read_rollouts(SAMPLE / "rollouts" / f"{s}.jsonl.gz"), data.read_videos(SAMPLE / "video" / f"{s}.tar")) for s in data.rendered_shards(SAMPLE)}
    return [c for a, _ in d.values() for c in a], {k: v for _, b in d.values() for k, v in b.items()}


def spec_of(c):
    from raresimdiff.scenarios import schema as S
    return S.ScenarioSpec.from_dict({"scenario_id": c["id"], "parent_id": c["parent"], "seed": 0, "robot_profile": 0, "event": S.EVENTS.index(c["event"]),
                                     "task": S.TASKS.index(c["task"]), "severity": c["severity"], **{k: c[k] for k in ("env", "glob", "objects", "obstacles")}})


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    m = CausalVideoDiT(WMConfig(height=8, width=12, dim=32, depth=4, heads=2))
    for p in m.parameters():
        if not p.any():
            torch.nn.init.normal_(p, std=0.05)
    return m.eval()


# ---------------------------------------------------------------------------------------------- AC-01: video = commands = simulator
def test_recorded_commands_reproduce_recorded_states(sample):
    """Replays the stored 50 Hz commands of a clip in a fresh simulator: frame k must follow from the commands stored for frame k."""
    from raresimdiff.rl.env import ResidualScenarioEnv
    from raresimdiff.rl.pools import pool_from_specs
    from raresimdiff.simulation.mujoco_backend import ROBOT_JOINTS
    clips = [c for c in sample[0] if c["run"]["policy"] != "ppo"][:4]
    assert clips
    for c in clips:
        from raresimdiff.worldmodel.rollouts import SUB
        act = np.array(c["run"]["act"])
        spec = spec_of(c)
        env = ResidualScenarioEnv({"x": pool_from_specs([spec])}, {"x": 1.0}, seed=0)
        env.reset_with(spec, "wm")
        be, n = env.backend, 8                        # before contacts, rounding of the stored scenario (1e-4) stays harmless
        for k in range(1, n):
            for j in range(SUB):
                be.step(act[k, j])
            got = [float(be.data.qpos[be.qadr[q]]) for q in ROBOT_JOINTS]
            np.testing.assert_allclose(got, c["run"]["r"][k], atol=2e-3)


def test_video_shows_the_state_of_the_same_frame(sample):
    clips, vids = sample
    r = check(clips, vids)
    assert r["tracked"] > 60 and r["offset_px"] < 1.0 and abs(r["lag_frames"]) < 0.25, r
    late = copy.deepcopy(clips)
    for c in late:
        for q in ("r", "b"):
            c["run"][q] = c["run"][q][:1] + c["run"][q][:-1]
    assert check(late, vids)["lag_frames"] > 0.6      # the check itself notices a shift of one frame


def test_python_camera_equals_render_camera(sample):
    import json, tarfile
    for t in (SAMPLE / "video").glob("*.tar"):
        by = {c["id"]: c for c in sample[0]}
        with tarfile.open(t) as f:
            for m in f.getmembers():
                if m.name.endswith(".json"):
                    j = json.loads(f.extractfile(m).read())
                    V, _ = camera_matrices(by[m.name[:-5]]["camera"])
                    np.testing.assert_allclose(np.array(j["view"]).reshape(4, 4).T, V, atol=1e-5)


def test_keypoints_equal_simulator_geometry(sample):
    import mujoco
    from raresimdiff.simulation.mujoco_backend import ROBOT_JOINTS, MuJoCoBackend
    be = MuJoCoBackend()
    be.reset(spec_of(sample[0][0]))
    q = np.array([0.4, -0.2, 0.7, 0.3, 0.1, 0.02, 0.03])
    for n, v in zip(ROBOT_JOINTS, q):
        be.data.qpos[be.qadr[n]] = v
    mujoco.mj_forward(be.model, be.data)
    K, g = robot_keypoints(q[None])[0], lambda n: be.data.geom_xpos[mujoco.mj_name2id(be.model, mujoco.mjtObj.mjOBJ_GEOM, n)]
    np.testing.assert_allclose((K[3] + K[4]) / 2, g("palm"), atol=1e-6)
    np.testing.assert_allclose(K[5], g("finger_l_pad"), atol=1e-6)
    np.testing.assert_allclose(K[6], g("finger_r_pad"), atol=1e-6)


def test_pixels_and_world_points_agree(sample):
    P = np.random.default_rng(0).uniform([-1, -1, 0], [2, 1, 1], (50, 3))
    cam = sample[0][0]["camera"]
    q = project(P, cam)
    o, d = rays(q[:, :2], cam)
    np.testing.assert_allclose(o + d * q[:, 2:], P, atol=1e-9)
    P[:, 2] = 0.4
    np.testing.assert_allclose(at_height(project(P, cam)[:, :2], cam, 0.4), P[:, :2], atol=1e-9)


def test_table_hides_what_lies_behind_it():
    cam = {"cam": [0.85, -1.5, 1.3], "at": [0.85, 0, 0.5], "fov": 36.0}
    P = np.array([[0.85, 0.0, 0.55], [0.85, 0.75, 0.04], [0.85, -0.75, 0.04], [0.0, 0.0, 0.4]])      # on it, behind it, in front, robot side
    assert hidden_by_table(P, cam).tolist() == [False, True, False, False]


def test_robot_pose_is_recovered_from_pixels(sample):
    rng = np.random.default_rng(0)
    for c in sample[0]:
        r = np.array(c["run"]["r"])
        K = robot_keypoints(r)
        uv = project(K, c["camera"])[..., :2]
        q, misfit = fit_robot(uv, c["camera"])
        assert np.abs(robot_keypoints(q) - K).max() < 0.006 and misfit.max() < 5
        q, _ = fit_robot(uv + rng.normal(0, 0.7, uv.shape), c["camera"])                          # 0.7 px reading noise
        assert np.linalg.norm(robot_keypoints(q) - K, axis=-1).mean() < (0.012 if c["task"] == "grasp_lift" else 0.035)


# ---------------------------------------------------------------------------------------------- AC-02: splits
def test_split_is_decided_by_scenario(sample):
    from raresimdiff.worldmodel.rollouts import split_of
    for c in sample[0]:
        assert c["split"] == split_of(c["parent"])
    n = [split_of(f"x{i}") for i in range(4000)]
    assert 0.045 < n.count("test") / 4000 < 0.075 and 0.028 < n.count("val") / 4000 < 0.052


# ---------------------------------------------------------------------------------------------- model
def _inputs(B=2, T=10):
    g = torch.Generator().manual_seed(1)
    an = torch.zeros(B, T)
    an[:, 0] = 1
    r = lambda *s: torch.randn(*s, generator=g)
    return r(B, T, 16, 8, 12), torch.rand(B, T, generator=g), r(B, T, 24), r(B, T, 15), torch.tensor([False, True]), an, torch.arange(T)


@torch.no_grad()
def test_frames_never_see_the_future(net):
    z, t, a, e, d, an, pos = _inputs()
    y = net(z, t, a, e, d, an, pos)
    z2, a2 = z.clone(), a.clone()
    z2[:, 6:] += 1
    a2[:, 6:] += 1
    y2 = net(z2, t, a2, e, d, an, pos)
    assert torch.equal(y[:, :6], y2[:, :6]) and (y[:, 6:] - y2[:, 6:]).abs().max() > 1e-3


@torch.no_grad()
def test_cached_context_equals_full_window(net):
    z, t, a, e, d, an, pos = _inputs()
    y, c, H = net(z, t, a, e, d, an, pos), net.condition(a, e, d, an), 6
    m, _ = net.modulation(t[:, :H], c[:, :H])
    _, past = net.run(net.tokens(z[:, :H]), m, net.rope_t(pos[:H]), keep=True)
    m, q = net.modulation(t[:, H:], c[:, H:])
    y2 = net.finish(net.run(net.tokens(z[:, H:]), m, net.rope_t(pos[H:]), past=past), q)
    assert (y2 - y[:, H:]).abs().max() < 1e-5


@torch.no_grad()
def test_withheld_events_have_no_influence(net):
    z, t, a, e, _, an, pos = _inputs()
    on, off = torch.tensor([False, False]), torch.tensor([True, True])
    assert torch.equal(net(z, t, a, e, off, an, pos), net(z, t, a, e * 3, off, an, pos))
    assert not torch.equal(net(z, t, a, e, on, an, pos), net(z, t, a, e * 3, on, an, pos))


def test_noise_levels_anchor_clean_and_something_to_learn():
    t, c = noise_levels(5000, 16, torch.randint(1, 30, (5000,)), FlowConfig(), torch.Generator().manual_seed(0))
    assert (t[:, 0] == 0).all() and not c[:, 0].any() and c.any(1).all() and 0 <= t.min() and t.max() < 1
    first = noise_levels(5000, 16, torch.ones(5000, dtype=torch.long), FlowConfig(), torch.Generator().manual_seed(0))[1]
    assert (first.sum(1) == 15).float().mean() > 0.3      # "only the anchor is known" is trained, every video starts that way


def test_full_size_model_and_overfit():
    assert 50e6 < count_params(CausalVideoDiT(WMConfig())) < 60e6
    torch.manual_seed(0)
    m, fc = CausalVideoDiT(WMConfig(height=4, width=4, dim=64, depth=2, heads=4)), FlowConfig()
    g = torch.Generator().manual_seed(0)
    b = {"z": torch.randn(4, 16, 16, 4, 4, generator=g) * 0.3 + torch.randn(4, 1, 16, 4, 4, generator=g), "act": torch.randn(4, 16, 24, generator=g),
         "ev": torch.randn(4, 16, 15, generator=g), "start": torch.tensor([1, 1, 5, 9])}
    opt = torch.optim.AdamW(m.parameters(), 2e-3)
    L = []
    for i in range(80):
        loss = training_loss(m, b, fc, torch.Generator().manual_seed(i % 4))
        opt.zero_grad()
        loss.backward()
        opt.step()
        L.append(loss.item())
    assert np.mean(L[-8:]) < 0.55 * np.mean(L[:4]), (L[:4], L[-8:])


# ---------------------------------------------------------------------------------------------- step skipping
def _roll(net, cache=None):
    g = torch.Generator().manual_seed(2)
    return rollout(net, torch.randn(1, 16, 8, 12, generator=g), torch.randn(1, 9, 24, generator=g), torch.randn(1, 9, 15, generator=g), FlowConfig(steps=8), seed=3, cache=cache)


@pytest.mark.parametrize("method", ["dicache", "worldcache"])
def test_step_skipping(net, method):
    full, off, on = _roll(net), StepSkipper(CacheConfig(method, thresh=0.0)), StepSkipper(CacheConfig(method, thresh=10.0))
    assert torch.equal(_roll(net, off), full) and off.stats()["skipped_steps"] == 0 and off.stats()["blocks_run"] == 1
    y = _roll(net, on)
    s = on.stats()
    # 8 steps: 1 warm-up step (20 %), the last step is always computed, 6 of 8 skipped at one probe block of four
    assert s["skipped_steps"] == pytest.approx(6 / 8) and s["blocks_run"] == pytest.approx((2 * 4 + 6) / 32)
    assert torch.isfinite(y).all() and not torch.equal(y, full)


# ---------------------------------------------------------------------------------------------- AC-03 / AC-04: the audit sees faults
def _read(P, c, rng, noise=0.7):
    """What a reader with 0.7 px noise would deliver for the 3D robot points P."""
    r, misfit = fit_robot(project(P, c["camera"])[..., :2] + rng.normal(0, noise, (*P.shape[:2], 2)), c["camera"])
    return c["task"], robot_keypoints(r), misfit


def test_audit_catches_injected_faults(sample):
    tr, rng = [(c, robot_keypoints(np.array(c["run"]["r"]))) for c in sample[0]], np.random.default_rng(0)
    A = audit.RobotAudit(0.08)
    A.calibrate([_read(P, c, rng) for c, P in tr for _ in range(3)])
    again = [A.flags(*_read(P, c, rng)) for c, P in tr for _ in range(3)]                       # same clips, new reading noise
    for k in ("shape", "jerk"):
        assert np.mean(np.concatenate([f[k] for f in again])) < 0.15
    for c, P in tr:
        s = 0.06 if c["task"] == "grasp_lift" else 0.20
        Q = P.copy()
        Q[:, 3] += s * (P[:, 3] - P[:, 4]) / 0.18                                               # palm stretched to one side
        assert A.flags(*_read(Q, c, rng))["shape"].mean() > 0.7, (c["id"], s)
        Q = P.copy()
        Q[len(P) // 2:] += [0.25, 0, 0]                                                         # the robot jumps between two frames
        assert A.flags(*_read(Q, c, rng))["jerk"].any(), c["id"]


def test_object_report_sees_teleport_floating_and_vanishing(sample):
    c = next(c for c in sample[0] if c["task"] == "grasp_lift")
    cam, T = c["camera"], np.repeat(np.array([c["run"]["o"][0][0][:3]]), 50, 0)                 # the object stays on the bench
    px, yes = lambda P: project(P, cam)[:, :2], np.ones(50, bool)
    ok = audit.object_report(px(T), yes, T, cam)
    assert ok["obj_err_mm"] < 1e-6 and ok["outcome"]
    side = np.cross(np.array(cam["at"]) - np.array(cam["cam"]), [0, 0, 1.0])
    J = T.copy()
    J[25:] += 0.2 * side / np.linalg.norm(side)
    bad = audit.object_report(px(J), yes, T, cam)
    assert bad["obj_err_mm"] == pytest.approx(100, abs=3) and not bad["outcome"]
    assert not audit.object_report(px(T), ~yes, T, cam)["outcome"]                              # it vanished in the video only
    fall = T.copy()
    fall[-20:, 2] = np.linspace(T[-20, 2], 0.05, 20)
    fall[-6:, 2] = 0.05                                                                         # truth: on the floor; video: still up
    assert not audit.object_report(px(T), yes, fall, cam)["outcome"]


def test_trolley_report_ignores_absent_and_swapped(sample):
    cam = next(c for c in sample[0] if c["task"] == "navigate")["camera"]
    t = np.stack([np.stack([np.linspace(0, 1, 9), np.zeros(9)], 1), np.stack([np.ones(9), np.linspace(1, 0, 9)], 1)], 1)
    px = lambda q: project(np.concatenate([q, np.full((*q.shape[:2], 1), 0.4)], -1), cam)[..., :2]
    assert audit.trolley_report(px(t[:, ::-1]), t, cam)["trolley_err_mm"] < 1e-6
    one = t.copy()
    one[:, 1] = np.nan
    assert audit.trolley_report(px(t + 0.1), one, cam)["trolley_err_mm"] == pytest.approx(1000 * 0.1 * 2 ** 0.5)
    assert audit.trolley_report(px(t), np.full_like(t, np.nan), cam) == {}


# ---------------------------------------------------------------------------------------------- AC-05: everything, end to end
@pytest.fixture(scope="module")
def mini(tmp_path_factory, sample):
    """Six clips of the sample cut to 18 frames: the frame autoencoder needs about 0.3 s per frame on a CPU."""
    import gzip, io, json, tarfile
    d, N = tmp_path_factory.mktemp("mini"), 18
    idx = json.loads((SAMPLE / "index.json").read_text())
    (d / "rollouts").mkdir()
    clips = [dict(c, frames=N, run={k: v[:N] if k in ("r", "o", "b", "eye", "hit", "act", "ev") else v for k, v in c["run"].items()}) for c in sample[0][:6]]
    with gzip.open(d / "rollouts" / "shard_000.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(c) + "\n" for c in clips)
    (d / "video").mkdir()
    with tarfile.open(d / "video" / "shard_000.tar", "w") as t:
        for c in clips:
            data.write_mp4(d / "x.mp4", data.decode_mp4(sample[1][c["id"]])[:N], crf=12)
            b = (d / "x.mp4").read_bytes()
            m = tarfile.TarInfo(c["id"] + ".mp4")
            m.size = len(b)
            t.addfile(m, io.BytesIO(b))
    idx["clips"] = [dict(x, frames=N, shard="shard_000.jsonl.gz") for x in idx["clips"][:6]]
    (d / "index.json").write_text(json.dumps(idx))
    return d


@pytest.fixture(scope="module")
def smoke(tmp_path_factory, mini):
    from raresimdiff.worldmodel import run
    out = tmp_path_factory.mktemp("wm")
    args = ["--config", str(ROOT / "configs" / "worldmodel_smoke.yaml"), "--data", str(mini), "--runs", str(out), "--allow-cpu"]
    run.main(args + ["--estimate-only"])
    assert not list(out.glob("smoke_*"))                       # the estimate trains nothing
    run.main(args)
    return next(out.glob("smoke_*")), args


def test_pipeline_end_to_end(smoke, sample, capsys):
    from raresimdiff.worldmodel import run
    d, args = smoke
    for f in ("COMPLETED", "PLAN.json", "evaluation/results.json", "evaluation/REPORT.md", "export/reader.pth", "export/decoder.pth", "export/config.json"):
        assert (d / f).exists(), f
    assert list((d / "evaluation" / "videos").glob("*.mp4")) and list((d / "export").glob("rareworld_*.safetensors")) and list((d / "previews").glob("*.mp4"))
    before = (d / "evaluation" / "results.json").read_bytes()
    run.main(args)                                             # a finished run is left alone
    assert "never overwritten" in capsys.readouterr().out and (d / "evaluation" / "results.json").read_bytes() == before
    st = data.Store(d / "store")
    c = next(c for c in sample[0] if c["split"] == "train")
    k = next(q for q in st.clips if q["id"] == c["id"])
    np.testing.assert_allclose(st.truth(k, "act"), np.array(c["run"]["act"]).reshape(c["frames"], -1)[:k["frames"]], atol=1e-6)
    w = data.Windows(st, "train", 16, 8, 0)
    b, b2 = w.batch(5), w.batch(5)
    assert all(torch.equal(b[q], b2[q]) for q in b) and b["z"].shape == (8, 16, 16, 28, 48)
    assert (b["act"][:, 0] == 0).all()                         # the anchor is frame 0 of the clip


def test_interrupted_training_continues_identically(smoke, tmp_path):
    from raresimdiff.worldmodel import run
    from raresimdiff.worldmodel.train import WMTrainer
    c = run.load(ROOT / "configs" / "worldmodel_smoke.yaml")
    st = data.Store(smoke[0] / "store")
    mk = lambda n: WMTrainer(c["mc"], c["fc"], c["train"], 7, "cpu", tmp_path / n, total=4, log=lambda *_: None)
    a = mk("a")
    a.train(st)
    b = mk("b")
    b.total = 4
    win = data.Windows(st, "train", 16, c["train"]["batch"], 7, c["train"]["focus"])
    for s in range(2):
        b.update(win.batch(s))
    b.dir.mkdir()
    b.save()
    r = mk("b")
    r.load()
    r.train(st)
    assert r.step == 4 and all(torch.equal(x, y) for x, y in zip(a.ema.model.state_dict().values(), r.ema.model.state_dict().values()))


def test_plan_refuses_a_gpu_that_is_too_slow(mini):
    from raresimdiff.worldmodel import run
    c = run.load(ROOT / "configs" / "worldmodel_smoke.yaml")
    c["train"].update(min_steps=10 ** 9)
    out = []
    assert not run.plan(c, mini, "cpu", out.append)["ok"] and any("ABORT" in m for m in out)
