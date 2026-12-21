"""Kinematic replay only. No contact forces or dynamic grasp verification."""
import mink
import mujoco as mj
import numpy as np
from .scene import DROP

DT = 1 / 60


def blend(t):
    return t**3 * (10 - 15*t + 6*t*t)


class Arm:
    def __init__(self, model, data):
        self.m, self.d = model, data
        self.cfg = mink.Configuration(model)
        self.task = mink.FrameTask("tcp", "site", position_cost=1., orientation_cost=0.)
        names = [model.joint(i).name for i in range(model.njnt)]
        self.arm = [i for i, n in enumerate(names) if n.startswith(
            ("right_shoulder_", "right_wrist_", "right_elbow_"))]
        assert len(self.arm) == 7 and model.nq == model.nv == 43
        self.freeze = mink.DofFreezingTask(model, sorted(set(range(model.nv)) - set(self.arm)))
        self.home = data.qpos.copy()

    def position(self):
        return self.d.site("tcp").xpos.copy()

    def move(self, goal, frames=70):
        start = self.position()
        self.cfg.update(self.d.qpos)
        for k in range(1, frames+1):
            point = start + blend(k/frames) * (goal-start)
            self.task.set_target(mink.SE3.from_translation(point))
            vel = mink.solve_ik(self.cfg, [self.task], DT, "quadprog",
                                damping=1e-4, constraints=[self.freeze])
            self.cfg.integrate_inplace(vel, DT)
            self.d.qpos[self.arm] = self.cfg.q[self.arm]
            mj.mj_forward(self.m, self.d)
            yield
        if np.linalg.norm(self.position()-goal) > .005:
            raise RuntimeError(f"Unreachable waypoint {goal}, stopped at {self.position()}")

    def pose(self, goal, frames):
        start = self.d.qpos.copy()
        for k in range(1, frames+1):
            self.d.qpos[:] = start + blend(k/frames)*(goal-start)
            mj.mj_forward(self.m, self.d)
            yield

    def hand(self, close):
        goal = self.d.qpos.copy()
        for finger in ("index", "middle", "thumb"):
            for j in (0, 1):
                idx = self.m.joint(f"right_hand_{finger}_{j}_joint").qposadr[0]
                goal[idx] = (-.55 if finger == "thumb" else .75) if close else 0.
        yield from self.pose(goal, 25)


def cycle(model, data, name, target):
    arm = Arm(model, data)
    tool = data.mocap_pos[model.body(name).mocapid[0]]
    up = np.array([0., 0., .105])
    for state, path in [("approach", arm.move(target+up)), ("lower", arm.move(target, 40)),
                        ("close", arm.hand(True))]:
        for _ in path:
            yield state
    offset = tool - arm.position()
    if np.linalg.norm(offset) > .012:
        raise RuntimeError("Grasp missed, refusing to attach")
    for state, point in [("lift", target+up), ("transfer", DROP+up-offset),
                         ("place", DROP-offset)]:
        for _ in arm.move(point):
            tool[:] = arm.position()+offset
            mj.mj_forward(model, data)
            yield state
    if np.linalg.norm(tool-DROP) > .006:
        raise RuntimeError("Delivery missed")
    for _ in arm.hand(False):
        yield "release"
    for _ in arm.move(DROP+up, 40):
        yield "retreat"
    for _ in arm.pose(arm.home, 90):
        yield "home"
