"""Five events that the RareSimDiff generator was never trained on. The scene layout still comes from the generator; the event itself is drawn
from the rules below and acts through MuJoCo (actuators, damping, forces, contacts), never by editing positions.

  person_crossing  a person walks across the corridor: steadily, with a stop in the middle, or turning back
  door_closing     a sliding glass door closes the corridor, waits and opens again; it reverses when it touches the robot
  wet_floor        inside a puddle the wheels lose traction; the drain slope pulls sideways and uneven grip turns the base
  command_delay    from some moment on, every command reaches the motors late
  joint_stuck      wheels, arm reach, arm lift or gripper stop following commands, for a while or for good

A scenario carries its event in `provenance["rare"]`, a plain dict that the 3D lab also uses to draw the person, the door and the puddle.
"""
from __future__ import annotations
import re
from typing import Dict, List, Optional
import numpy as np

from ..scenarios import schema as S
from ..simulation.events import EventInjector
from ..simulation.mjcf import C_BASE, C_HAND, C_OBS
from ..simulation.mujoco_backend import MuJoCoBackend

RARE = ("person_crossing", "door_closing", "wet_floor", "command_delay", "joint_stuck")
SIGNAL = ("traction_loss", "slide_force", "spin_torque", "delay", "stuck_wheels", "stuck_reach", "stuck_lift", "stuck_grip")
JOINTS = ("wheels", "reach", "lift", "grip")
CRUISE = 0.8                                       # m/s, speed of the scripted controller
PERSON_R, PERSON_H = 0.22, 1.70
DOOR_T, DOOR_HALF, DOOR_H, GAP, WALL_END = 0.03, 0.54, 1.10, 0.50, 1.65      # half thickness, half width, height, half opening, end of the partitions
SLIDE_SCALE, SPIN_SCALE = 5.0, 0.5
FOREVER = 99.0


# ---------------------------------------------------------------------------------------------------- physics
class RareInjector(EventInjector):
    """Runs after the commands were written to data.ctrl, so it can delay or replace them."""

    def __init__(self, spec: S.ScenarioSpec, ids: dict, backend: "RareBackend"):
        super().__init__(spec, ids)
        self.r, self.be, self.k, self.sent = spec.provenance["rare"], backend, 0, []
        self.kind = self.r["kind"]
        self.signal = np.zeros(len(SIGNAL))
        self.state, self.t1, self.v, self.frozen, self.normal = "wait", 0.0, 0.0, None, None

    def apply(self, model, data, t: float, dt: float):
        super().apply(model, data, t, dt)          # crossing trolleys, if the layout has them
        self.signal[:] = 0.0
        getattr(self, "_" + self.kind)(model, data, t, dt)
        self.k += 1

    def _touched(self) -> bool:
        return self.be.get_contacts()["robot_obstacle"] > 0

    def _drive(self, data, target: float, dt: float, acc: float):
        self.v += float(np.clip(target - self.v, -acc * dt, acc * dt))
        d, aid = self.r["dir"], self.ids["obstacle_act"][0]
        data.ctrl[aid[0]], data.ctrl[aid[1]] = self.v * d[0], self.v * d[1]

    def _pos(self, data) -> float:                 # signed distance walked along the crossing direction
        ob, d = self.spec.obstacles[0], self.r["dir"]
        p = data.xpos[self.be.obs_body[0]]
        return float((p[0] - ob.x0) * d[0] + (p[1] - ob.y0) * d[1])

    def _person_crossing(self, model, data, t, dt):
        r, s, goal = self.r, self._pos(data), 0.0
        if self.state == "wait" and t >= r["onset"]:
            self.state = "go"
        if self.state in ("go", "leave", "back") and self._touched():
            self.state = "hit"
        if self.state == "go":
            goal = r["speed"]
            if r["mode"] != "steady" and s >= r["stop_at"]:
                self.state, self.t1 = "stand", t + r["pause"]
            elif s >= r["length"]:
                self.state = "end"
        if self.state == "stand":
            goal = 0.0
            if t >= self.t1:
                self.state = "back" if r["mode"] == "back" else "leave"
        if self.state == "leave":
            goal = r["speed"]
            self.state = "end" if s >= r["length"] else "leave"
        if self.state == "back":
            goal = -r["speed"]
            self.state = "end" if s <= 0.05 else "back"
        if self.state in ("end", "hit"):
            goal = 0.0
        self.triggered |= self.state != "wait"
        self._drive(data, goal, dt, 3.0 if self.state != "hit" else 12.0)

    def _door_closing(self, model, data, t, dt):
        r, s, goal = self.r, self._pos(data), 0.0
        if self.state == "wait" and t >= r["onset"]:
            self.state = "close"
        if self.state == "close" and self._touched():          # safety edge
            self.state = "open"
        if self.state == "close":
            goal = min(r["speed"], 0.08 + 4.0 * max(r["length"] - s, 0.0))
            if s >= r["length"] - 0.01:
                self.state, self.t1 = "shut", t + r["hold"]
        if self.state == "shut" and t >= self.t1:
            self.state = "open"
        if self.state == "open":
            goal = -min(r["speed"], 0.08 + 4.0 * max(s, 0.0))
            if s <= 0.01:
                self.state = "end"
        if self.state in ("shut", "end"):
            goal = 0.0
        self.triggered |= self.state != "wait"
        self._drive(data, goal, dt, 4.0)

    def _wet_floor(self, model, data, t, dt):
        r, b = self.r, self.be
        aid, dof = [b.act_id[n] for n in ("a_bx", "a_by", "a_byaw")], [b.vadr[n] for n in ("base_x", "base_y", "base_yaw")]
        if self.normal is None:
            self.normal = model.actuator_gainprm[aid, 0].copy(), model.dof_damping[dof].copy()
        x, y = data.qpos[b.qadr["base_x"]], data.qpos[b.qadr["base_y"]]
        wet = ((x - r["x"]) / r["rx"]) ** 2 + ((y - r["y"]) / r["ry"]) ** 2 < 1.0
        k = r["traction"] if wet else 1.0
        model.actuator_gainprm[aid, 0], model.actuator_biasprm[aid, 2], model.dof_damping[dof] = self.normal[0] * k, -self.normal[0] * k, self.normal[1] * k
        data.qfrc_applied[dof] = [0.0, r["slide"], r["spin"]] if wet else 0.0
        if wet:
            self.signal[:3] = 1.0 - k, r["slide"] / SLIDE_SCALE, r["spin"] / SPIN_SCALE
            self.triggered = True

    def _command_delay(self, model, data, t, dt):
        r, aid = self.r, list(self.be.act_id.values())
        self.sent.append(data.ctrl[aid].copy())
        if t >= r["onset"]:
            if self.frozen is None:
                self.frozen = max(self.k - 1, 0)               # the last command that arrived in time
            data.ctrl[aid] = self.sent[max(self.frozen, self.k - int(round(r["delay"] / dt)))]
            self.signal[3] = r["delay"]
            self.triggered = True

    def _joint_stuck(self, model, data, t, dt):
        r, b = self.r, self.be
        if not r["onset"] <= t < r["onset"] + r["duration"]:
            return
        names = {"wheels": ("a_bx", "a_by", "a_byaw"), "reach": ("a_reach",), "lift": ("a_lift",), "grip": ("a_fl", "a_fr")}[r["joint"]]
        aid = [b.act_id[n] for n in names]
        if self.frozen is None:
            q = {"a_reach": "reach", "a_lift": "lift", "a_fl": "finger_l", "a_fr": "finger_r"}
            if r["joint"] == "wheels":
                self.frozen = np.zeros(3)                      # brakes on
            elif r["joint"] == "grip" and b.get_contacts()["finger_target"] > 0:
                self.frozen = data.ctrl[aid].copy()            # already closed on the object: it stays closed
            else:
                self.frozen = np.array([data.qpos[b.qadr[q[n]]] for n in names])
        data.ctrl[aid] = self.frozen
        self.signal[4 + JOINTS.index(r["joint"])] = 1.0
        self.triggered = True


class RareBackend(MuJoCoBackend):
    def _build_injector(self, scenario, ids):
        return RareInjector(scenario, ids, self)

    def _build_xml(self, scenario) -> str:
        xml, r = super()._build_xml(scenario), scenario.provenance["rare"]
        if r["kind"] not in ("person_crossing", "door_closing"):
            return xml
        person = r["kind"] == "person_crossing"
        h, size = (PERSON_H / 2, f"{PERSON_R} {PERSON_H / 2}") if person else (DOOR_H / 2, f"{DOOR_T} {DOOR_HALF} {DOOR_H / 2}")

        def sub(pattern, repl):
            nonlocal xml
            xml, n = re.subn(pattern, repl, xml)
            assert n == 1, pattern
        sub(r'(<body name="obs0" pos="[^ ]+ [^ ]+) 0\.4"', rf'\1 {h}"')
        sub(r'<geom name="obs0_geom" type="box" size="[^"]+" mass="40"', f'<geom name="obs0_geom" type="{"cylinder" if person else "box"}" size="{size}" mass="{65 if person else 30}"')
        if not person:
            sub(r'(<velocity name="obs0_avy" [^/]+)/>', r'\1 forcerange="-150 150"/>')
            c = (GAP + WALL_END) / 2
            walls = "".join(f'<geom name="obswall_{i}" type="box" pos="{r["x"]:.5f} {s * c:.4f} {DOOR_H / 2}" size="{DOOR_T} {(WALL_END - GAP) / 2:.4f} {DOOR_H / 2}" '
                            f'contype="{C_OBS}" conaffinity="{C_BASE | C_HAND}"/>' for i, s in enumerate((-1, 1)))
            xml = xml.replace("</worldbody>", walls + "</worldbody>")
        return xml


# ---------------------------------------------------------------------------------------------------- rules
def _free(spec: S.ScenarioSpec, test) -> bool:
    return not any(test(o.x, o.y, S.asset_footprint_radius(o.asset_id, o.scale)) for o in spec.objects)


def _person(spec, s, j, rng) -> Dict:
    goal = spec.env["goal_distance"]
    for _ in range(60):
        x0, side = float(rng.uniform(1.2, max(1.3, goal - 0.6))), float(rng.choice([-1, 1]))
        y0 = side * float(rng.uniform(1.05, 1.55))
        if _free(spec, lambda x, y, r: np.hypot(x - x0, y - y0) < r + PERSON_R + 0.05):
            break
    else:
        return {}
    v, a = 0.6 + 1.0 * j(), float(rng.uniform(-0.2, 0.2))
    d = [float(np.sin(a)), float(-side * np.cos(a))]
    mode = str(rng.choice(["steady", "pause", "back"], p=[0.5, 0.3, 0.2]))
    late = float(rng.choice([-1, 1])) * (1 - j()) * 1.8 + float(rng.uniform(-0.2, 0.2))       # high severity: both arrive together
    onset = float(np.clip((x0 - 0.45) / CRUISE - (abs(y0) - 0.35) / v + late, 0.3, 4.0))
    spec.obstacles = [S.ObstacleSpec(0, x0, y0, v * d[0], v * d[1], PERSON_R, 0.0)]
    return {"onset": onset, "speed": v, "dir": d, "mode": mode, "stop_at": abs(y0) - float(rng.uniform(-0.2, 0.4)), "pause": float(rng.uniform(0.5, 2.0)),
            "length": abs(y0) + float(rng.uniform(1.05, 1.45)), "look": int(rng.integers(0, 2 ** 30))}


def _door(spec, s, j, rng) -> Dict:
    goal = spec.env["goal_distance"]
    side, line = float(rng.choice([-1, 1])), lambda xd: (lambda x, y, r: abs(x - xd) < r + DOOR_T + 0.03 and abs(y) < WALL_END + r + 0.05)
    for _ in range(60):
        xd = float(rng.uniform(1.25, max(1.35, goal - 0.7)))
        if _free(spec, line(xd)):
            break
    else:                                          # a crowded floor: the objects on the door line are removed
        spec.objects = [o for o in spec.objects if not line(xd)(o.x, o.y, S.asset_footprint_radius(o.asset_id, o.scale))]
    v, travel = 0.35 + 0.9 * j(), 2 * DOOR_HALF
    late = float(rng.choice([-1, 1])) * (1 - j()) * 1.5 + float(rng.uniform(-0.2, 0.2))
    onset = float(np.clip(xd / CRUISE - travel / v * rng.uniform(0.35, 0.95) + late, 0.3, 4.0))
    spec.obstacles = [S.ObstacleSpec(0, xd, side * travel, 0.0, -side * v, DOOR_HALF, 0.0)]
    return {"onset": onset, "speed": v, "dir": [0.0, -side], "length": travel, "hold": float(rng.uniform(0.8, 2.2)), "x": xd, "side": side}


def _wet(spec, s, j, rng) -> Dict:
    goal, sg = spec.env["goal_distance"], lambda: float(rng.choice([-1, 1]))
    x, y = float(rng.uniform(1.0, max(1.1, goal - 0.7))), float(rng.uniform(-0.15, 0.15))
    rx, ry = float(rng.uniform(0.45, 0.9)), float(rng.uniform(0.4, 0.68))
    out = {"x": x, "y": y, "rx": rx, "ry": ry, "traction": 0.25 - 0.23 * j(), "slide": sg() * (0.5 + 4.0 * j()), "spin": sg() * (0.02 + 0.33 * j()),
           "look": int(rng.integers(0, 2 ** 30)), "sign": None}
    for _ in range(40):                            # a warning sign beside the lane, clear of objects and trolley paths
        p = [x + float(rng.uniform(-0.6, 0.6)), sg() * float(rng.uniform(0.88, 1.15))]
        if _free(spec, lambda a, b, r: np.hypot(a - p[0], b - p[1]) < r + 0.22) and all(
                abs(o.x0 + o.vx * 0.8 - p[0]) > o.half_size + 0.55 for o in spec.obstacles):
            out["sign"] = p
            break
    return out


def _delay(spec, s, j, rng) -> Dict:
    lo, hi = (0.3, 1.8) if spec.task == 0 else (0.3, 2.5)          # early enough to disturb the alignment with the object
    return {"onset": float(rng.uniform(lo, hi)), "delay": float(0.02 * round((0.12 + 0.68 * j()) / 0.02))}


def _stuck(spec, s, j, rng) -> Dict:
    if spec.task == 1:
        return {"joint": "wheels", "onset": float(rng.uniform(0.5, 3.0)), "duration": 0.5 + 2.5 * j()}
    joint = str(rng.choice(JOINTS, p=[0.2, 0.3, 0.25, 0.25]))
    lo, hi = {"wheels": (0.5, 1.0), "reach": (1.0, 2.2), "grip": (1.6, 2.7), "lift": (2.4, 3.4)}[joint]     # when the scripted grasp needs this joint
    return {"joint": joint, "onset": float(rng.uniform(lo, hi)), "duration": FOREVER if j() > 0.5 else float(rng.uniform(0.3, 1.5))}


RULES = {"person_crossing": _person, "door_closing": _door, "wet_floor": _wet, "command_delay": _delay, "joint_stuck": _stuck}


def add_event(layout: S.ScenarioSpec, kind: str, severity: float, rng: np.random.Generator) -> Optional[S.ScenarioSpec]:
    """Copy of `layout` (nominal, or with crossing trolleys) with one new event; None if the event does not fit into the scene."""
    spec = S.ScenarioSpec.from_dict(layout.to_dict())
    j = lambda: float(np.clip(severity + rng.normal(0, 0.1), 0, 1))
    r = RULES[kind](spec, severity, j, rng)
    if not r:
        return None
    spec.severity = float(severity)
    spec.provenance = {**spec.provenance, "rare": {"kind": kind, **r}}
    return spec


def fits(spec: S.ScenarioSpec, be: RareBackend) -> List[str]:
    """Reasons to reject the start state (the same limits as validate_scenario); empty = usable."""
    try:
        be.reset(spec)
    except Exception as e:
        return ["compile: " + str(e)[:80]]
    st = be.settle_stats
    return [n for n, bad in (("unstable", not st["finite"]), ("penetration", st["max_penetration"] > be.cfg.penetration_tol), ("contact", st["robot_contacts"] > 0),
                             ("moving", st["max_obj_speed"] > 0.05), ("off support", not st["on_support"])) if bad]
