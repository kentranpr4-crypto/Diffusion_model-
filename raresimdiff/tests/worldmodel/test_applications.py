"""The two applications: runtime monitor and command choice. Everything here is checked without a trained network."""
import json
import numpy as np
import pytest
import torch

from raresimdiff.scenarios.generator import generate_conditioned
from raresimdiff.worldmodel import choose, monitor
from raresimdiff.worldmodel import rollouts as RO
from raresimdiff.worldmodel.data import truth_arrays
from raresimdiff.worldmodel.flow import FlowConfig, next_frames, rollout
from raresimdiff.worldmodel.model import CausalVideoDiT, WMConfig
from raresimdiff.worldmodel.rare_events import RareBackend, add_event, fits


def clips_of(event, n, task, severity=0.8, seed=0, kinds=("baseline",)):
    from raresimdiff.scenarios import schema as S
    rng, out, be, RO._W["policy"] = np.random.default_rng(seed), [], RareBackend(), None
    known = event in S.EVENTS
    for i, l in enumerate(generate_conditioned(S.EVENTS.index(event) if known else 0, severity if known else 0.0, 4 * n, base_seed=90 + seed, task=task)):
        s = l if known else add_event(l, event, severity, rng)
        if s is None or not known and fits(s, be) or len(out) >= n * len(kinds):
            continue
        s.parent_id = s.scenario_id = f"{event}-{task}-{seed}-{i}"
        out += [json.loads(json.dumps(RO._r(c))) for c in RO._job((s.to_dict(), kinds, int(rng.integers(1e6)), "test"))]
    return out


class Truth:
    """Store without pictures."""

    def __init__(self, clips):
        self.d = {c["id"]: truth_arrays(c) for c in clips}

    def truth(self, c, k):
        return self.d[c["id"]][k]


@pytest.fixture(scope="module")
def decisions():
    clips = clips_of("moving_obstacle", 5, 1, 0.7) + clips_of("person_crossing", 5, 1) + clips_of("door_closing", 5, 1)
    D = [(c, f) for c in clips if (f := choose.decision_frame(c)) is not None]
    assert len(D) >= 8 and len({c["event"] for c, _ in D}) == 3
    return D, [choose.outcomes(c, f) for c, f in D]


# ---------------------------------------------------------------------------------------------- command choice
def paths(t):
    out = {}
    for n in choose.CANDIDATES:
        p = np.array(t[n]["path"])
        out[n] = p[:, :2], p[:, 2:].reshape(len(p), -1, 2)
    return out


def test_geometry_agrees_with_contacts(decisions):
    ok = [(choose.gaps(xy, ob, c).min() < 0.005) == t[n]["collided"] for (c, _), t in zip(*decisions) for n, (xy, ob) in paths(t).items()]
    assert np.mean(ok) > 0.93, np.mean(ok)


def test_perfect_imagination_reaches_the_best_choice(decisions):
    D, T = decisions
    best = choose.summary(choose.references(T)["best candidate in hindsight"], T)
    x0 = [c["run"]["r"][f][0] for c, f in D]
    mine = choose.summary([choose.pick(paths(t), x, c, 0.005) for (c, _), t, x in zip(D, T, x0)], T)
    go = choose.summary(["go"] * len(D), T)
    assert mine["utility"] > best["utility"] - 0.3 and go["utility"] < best["utility"] - 0.5, (mine, best, go)


def test_outcomes_start_from_the_recorded_state(decisions):
    (c, f), t = decisions[0][0], decisions[1][0]
    be, _ = choose._at(c, f)
    np.testing.assert_allclose([be.data.qpos[be.qadr[q]] for q in ("base_x", "base_y")], c["run"]["r"][f][:2], atol=0.01)
    assert abs(t["stop"]["progress"]) < 0.05 and t["go"]["progress"] > 0.05


def test_constant_velocity_extrapolates_and_stops_the_door():
    k = np.arange(choose.LOOK)[:, None]
    seen = (np.array([[1.0, -1.0]]) + k * [[0.01, 0.05]])[:, None]
    ob = choose.constant_velocity(np.zeros(2), seen, {})["go"][1]
    np.testing.assert_allclose(ob[9, 0], [1.0 + 0.01 * 14, -1.0 + 0.05 * 14], atol=1e-9)
    ob = choose.constant_velocity(np.zeros(2), seen, {"extra": {"kind": "door_closing", "side": -1}})["go"][1]
    assert ob[..., 1].max() <= 0


# ---------------------------------------------------------------------------------------------- monitor
def test_joint_residuals_see_jams_and_delays_but_no_lost_object():
    normal = clips_of("nominal", 12, 0, 0.0, kinds=("baseline", "explore")) + clips_of("nominal", 8, 1, 0.0, seed=1, kinds=("baseline", "explore"))
    fault = {"joint_stuck": clips_of("joint_stuck", 6, 1, 0.9), "command_delay": clips_of("command_delay", 6, 0, 0.9), "wet_floor": clips_of("wet_floor", 6, 1, 0.9),
             "object_slip": clips_of("object_slip", 6, 0, 0.8)}
    all_ = normal + [c for v in fault.values() for c in v]
    st, got = Truth(all_), {}
    for wheels in (True, False):
        r = monitor.JointModel(st, normal, wheels).scores(all_)
        d = monitor.Detector(r, normal)
        got[wheels] = monitor.judge({c["id"]: d(r, c) for c in all_}, d.th, st, all_)
    assert got[True]["normal"]["false_alarms"] <= 0.06
    assert got[True]["joint_stuck"]["detected"] >= 0.8 and got[True]["command_delay"]["detected"] >= 0.8
    assert got[True]["object_slip"]["detected"] <= 0.35                                            # nothing in the joints tells that the object is gone
    assert got[False]["wet_floor"]["auroc"] >= got[True]["wet_floor"]["auroc"]                     # sliding is invisible to the wheels, not to the pose


def test_alarm_before_the_onset_is_not_a_detection():
    ev = np.zeros((20, RO.EV_DIM))
    ev[10:, 0] = 1
    c = [{"id": k, "event": "object_slip", "task": "grasp_lift", "frames": 20} for k in "abc"] + [{"id": "n", "event": "nominal", "task": "grasp_lift", "frames": 20}]
    st = Truth([])
    st.d = {k["id"]: {"ev": ev if k["id"] != "n" else 0 * ev} for k in c}
    s = {k: np.zeros(20) for k in "abcn"}
    s["a"][12], s["b"][3], s["b"][15] = 5, 5, 5
    r = monitor.judge(s, 1.0, st, c)
    assert r["object_slip"] == {"clips": 3, "detected": 0.3333, "early_false_alarm": 0.3333, "median_delay_s": 0.16, "auroc": pytest.approx(0.8333, abs=1e-3)}
    assert r["normal"] == {"clips": 1, "false_alarms": 0.0}


class Latents(Truth):
    def __init__(self, clips, seed=0):
        super().__init__(clips)
        g = torch.Generator().manual_seed(seed)
        self.z = torch.zeros(1, 16, 8, 12)
        self.t = {k: v for k, v in self.d[clips[0]["id"]].items()}
        self.q = {c["id"]: torch.randn(1, 16, 8, 12, generator=g) + 0.1 * torch.randn(c["frames"], 16, 8, 12, generator=g).cumsum(0) for c in clips}

    def latents(self, c):
        return self.q[c["id"]]


def test_monitor_predictions_use_only_earlier_frames():
    clips = clips_of("nominal", 2, 1, 0.0)
    st, fc = Latents(clips), FlowConfig(steps=2)
    torch.manual_seed(0)
    net = CausalVideoDiT(WMConfig(height=8, width=12, dim=32, depth=2, heads=2)).eval()
    for p in net.parameters():
        if not p.any():
            torch.nn.init.normal_(p, std=0.05)
    a = monitor.predict_from_real(net, st, clips, fc, 2, batch=4)
    c = clips[0]
    st.q[c["id"]] = st.q[c["id"]].clone()
    st.q[c["id"]][20:] += 1.0                                                                       # the future changes from frame 20 on
    b = monitor.predict_from_real(net, st, clips, fc, 2, batch=4)
    assert torch.equal(a[c["id"]][:21], b[c["id"]][:21]) and not torch.equal(a[c["id"]][21:25], b[c["id"]][21:25])      # chunk 17-20 saw frames up to 16
    h = monitor.hold(st, clips, 4)[c["id"]]
    assert torch.equal(h[1:5], st.latents(c)[:1].expand(4, -1, -1, -1)) and torch.equal(h[5], st.latents(c)[4])


@torch.no_grad()
def test_rollout_from_known_frames_continues_the_same_video():
    torch.manual_seed(0)
    net, fc = CausalVideoDiT(WMConfig(height=8, width=12, dim=32, depth=2, heads=2)).eval(), FlowConfig(steps=2)
    z, a, e = torch.randn(2, 5, 16, 8, 12), torch.randn(2, 9, 24), torch.randn(2, 9, 15)
    y = rollout(net, z, a, e, fc, seed=4)
    n = next_frames(net, z, a, e, torch.zeros(2, dtype=torch.bool), fc, torch.Generator().manual_seed(4))
    assert torch.equal(y[:, :5], z) and torch.equal(y[:, 5:], n)
