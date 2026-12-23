"""The five new events: they act through physics, only after their onset, and are described correctly by the stored event signal."""
import copy, json
import numpy as np
import pytest

from raresimdiff.scenarios.generator import generate_conditioned
from raresimdiff.worldmodel import data
from raresimdiff.worldmodel import rollouts as RO
from raresimdiff.worldmodel.rare_events import DOOR_HALF, JOINTS, RARE, RareBackend, add_event, fits

TASK = {"person_crossing": 1, "door_closing": 1, "wet_floor": 1, "command_delay": 0, "joint_stuck": 0}
OFF = {"wet_floor": {"traction": 1.0, "slide": 0.0, "spin": 0.0}}                                  # everything else: the event never starts


def make(kind, n=3, severity=0.7, seed=0, task=None):
    rng, out, be = np.random.default_rng(seed), [], RareBackend()
    for l in generate_conditioned(0, 0.0, 4 * n, base_seed=50 + seed, task=TASK[kind] if task is None else task):
        s = add_event(l, kind, severity, rng)
        if s is not None and not fits(s, be) and len(out) < n:
            out.append(s)
    assert len(out) == n
    return out


def replay(spec, acts):
    be, r, b = RareBackend(), [], []
    be.reset(spec)
    from raresimdiff.simulation.mujoco_backend import ROBOT_JOINTS
    for a in np.asarray(acts)[1:].reshape(-1, 6):
        be.step(a)
        r.append([float(be.data.qpos[be.qadr[n]]) for n in ROBOT_JOINTS])
        b.append([be.data.xpos[i][:2].copy() for i in be.obs_body.values()])
    return np.array(r), np.array(b), be


@pytest.mark.parametrize("kind", RARE)
def test_event_changes_the_physics_and_only_after_its_onset(kind):
    """Same scene, same commands, event switched off: nothing may differ before the event and something must differ after it."""
    changed = 0
    for spec in make(kind):
        run = RO.rollout(spec, "baseline", None, 1)
        off = copy.deepcopy(spec)
        off.provenance["rare"].update(OFF.get(kind, {"onset": 1e9}))
        (r, b, _), (r0, b0, _) = replay(spec, run["act"]), replay(off, run["act"])
        ev = np.abs(np.array(run["ev"]))
        assert ev.shape[1] == RO.EV_DIM and ev.max() > 0
        first = (int(np.flatnonzero(ev.max(1))[0]) - 1) * RO.SUB                                    # control steps before the first active frame
        assert np.abs(r[:first] - r0[:first]).max(initial=0) < 1e-9 and np.abs(b[:first] - b0[:first]).max(initial=0) < 1e-9
        changed += np.abs(b - b0).max(initial=0) > 0.3 if kind in RARE[:2] else np.abs(r - r0).max() > 0.02
    assert changed >= 2, changed


def test_recorded_run_is_reproduced_by_its_commands():
    spec = make("joint_stuck", 1)[0]
    run = RO.rollout(spec, "explore", None, 3)
    np.testing.assert_allclose(replay(spec, run["act"])[0][RO.SUB - 1::RO.SUB], np.array(run["r"])[1:], atol=1e-9)


def test_delayed_commands_arrive_exactly_later():
    spec = make("command_delay", 1)[0]
    r = spec.provenance["rare"]
    be, rng = RareBackend(), np.random.default_rng(0)
    be.reset(spec)
    sent, got = rng.uniform(0, 1, (150, 6)), []
    from raresimdiff.simulation.mujoco_backend import ACT_SCALE
    for a in sent:
        be.step(a)
        got.append(be.data.ctrl[[be.act_id[n] for n in ("a_bx", "a_by", "a_byaw", "a_reach", "a_lift", "a_fl")]].copy())
    k0, d = int(np.ceil(r["onset"] / 0.02 - 1e-9)), int(round(r["delay"] / 0.02))
    want = [a if k < k0 else sent[max(k0 - 1, k - d)] for k, a in enumerate(sent)]
    np.testing.assert_allclose(got, np.array(want) * ACT_SCALE, atol=1e-12)


def test_a_stuck_joint_stands_still():
    for spec in make("joint_stuck", 6, 0.9):
        r = spec.provenance["rare"]
        run = RO.rollout(spec, "baseline", None, 1)
        q, ev = np.array(run["r"]), np.array(run["ev"])[:, RO.EV_KNOWN + 4 + JOINTS.index(r["joint"])]
        on = np.flatnonzero(ev >= 1)[3:]                                                            # 0.24 s to come to rest
        if r["joint"] != "grip" and len(on) > 3:                                                    # fingers may be pushed by the object
            cols = {"wheels": [0, 1, 2], "reach": [3], "lift": [4]}[r["joint"]]
            assert np.ptp(q[on][:, cols], axis=0).max() < 0.02, r


def test_door_reopens_when_it_touches_the_robot():
    spec = make("door_closing", 1, seed=2)[0]
    r = spec.provenance["rare"]
    r.update(onset=0.0, speed=0.6)
    be = RareBackend()
    be.reset(spec)
    be.data.qpos[be.qadr["base_x"]] = r["x"]                                                       # the robot waits in the doorway
    y, hit = [], 0
    for _ in range(300):
        be.step(np.zeros(6))
        hit += be.get_contacts()["robot_obstacle"] > 0
        y.append(abs(be.data.xpos[be.obs_body[0]][1]))
    assert hit and min(y) > 0.2 + DOOR_HALF - 0.05 and y[-1] > 2 * DOOR_HALF - 0.05                 # never passed through the robot, open again at the end
    assert abs(be.data.qpos[be.qadr["base_y"]]) < 0.15


def test_moving_bodies_never_jump():
    for kind in ("person_crossing", "door_closing"):
        for spec in make(kind, 3, 0.9):
            _, b, _ = replay(spec, RO.rollout(spec, "baseline", None, 1)["act"])
            assert np.linalg.norm(np.diff(b[:, 0], axis=0), axis=-1).max() < 0.02 * 1.9             # at most 1.9 m/s


def test_stored_clip_gives_back_its_scenario():
    RO._W["policy"] = None
    for kind in RARE:
        spec = make(kind, 1)[0]
        c = json.loads(json.dumps(RO._r(RO._job((spec.to_dict(), ("baseline",), 5, "test"))[0])))
        assert c["event"] == kind and c["split"] == "test" and c["extra"]["kind"] == kind
        s = RO.spec_of(c)
        assert s.provenance["rare"]["kind"] == kind and s.event == spec.event and not fits(s, RareBackend())
        t = data.truth_arrays(c)
        assert t["ev"].shape == (c["frames"], RO.EV_DIM)


def test_first_part_of_the_dataset_is_padded():
    c = data.read_rollouts(next((data.Path(__file__).resolve().parents[1] / "assets" / "worldmodel_sample" / "rollouts").glob("*.gz")))[0]
    ev = np.array(c["run"]["ev"])
    t = data.truth_arrays(c)["ev"]
    assert ev.shape[1] == RO.EV_KNOWN and t.shape[1] == RO.EV_DIM and (t[:, RO.EV_KNOWN:] == 0).all()
    np.testing.assert_allclose(t[:, :RO.EV_KNOWN], ev, atol=1e-6)
