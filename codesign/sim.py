"""Pymunk simulation of one robot design on one task.

Welded beams are merged into their parent's rigid body (more stable than a
stiff joint). Parts of one robot never collide with each other.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pymunk

from .morph import (BEAM_MOTOR, BEAM_WELD, N_MAX, SPRING_SOFT, SPRING_STIFF,
                    STATIC_DIM, WHEEL, Design)

TASKS = ("locomote", "push", "hurdle")
DT = 1.0 / 50.0
SUBSTEPS = 4

DENSITY = 3.0
WHEEL_TORQUE = 6.0
WHEEL_SPEED = 10.0  # rad/s at full command
LIMB_TORQUE = 15.0
LIMB_SPEED = 8.0
LIMB_RANGE = 1.0  # target angle (rad) at full command
LIMB_LIMIT = 1.2
SPRING_LIMIT = 1.4
LIMB_KP = 10.0
SPRING_PARAMS = {SPRING_SOFT: (8.0, 0.5), SPRING_STIFF: (30.0, 1.5)}  # stiffness, damping
# pymunk's SimpleMotor drives (b.w - a.w) towards -rate.
MOTOR_SIGN = -1.0

MAX_SPEED = 40.0
MAX_SPIN = 100.0

DYN_DIM = 12
GLOB_DIM = 18
OBS_DIM = DYN_DIM + STATIC_DIM + GLOB_DIM

_GROUND_TYPE = 100
_BLOCK_TYPE = 101
BLOCK_SIZE = 0.5
HURDLE_HEIGHT = 0.45  # small and mid wheels cannot climb this
HURDLE_WIDTH = 0.8


@dataclass
class SimConfig:
    max_steps: int = 400
    perturb: float = 1.0  # scale of all randomisation; 0 disables it
    hold_steps: int = 25  # consecutive steps in the goal zone to succeed
    w_progress: float = 10.0
    w_approach: float = 2.0
    success_bonus: float = 10.0
    w_energy: float = 2e-4
    w_jitter: float = 2e-3
    explode_penalty: float = 5.0


class Sim:
    """One episode. Construct, then alternate `obs()` and `step(action)`."""

    def __init__(self, design: Design, task: str, seed: int, cfg: SimConfig | None = None):
        assert task in TASKS, task
        self.design = design
        self.task = task
        self.cfg = cfg or SimConfig()
        self.static = design.static_features()
        self.act_mask = design.act_mask()
        rng = np.random.default_rng(seed)
        p = self.cfg.perturb

        def jitter(scale):
            return 1.0 + p * scale * float(rng.uniform(-1.0, 1.0))

        self.space = pymunk.Space()
        self.space.gravity = (0.0, -9.81)
        self.space.iterations = 20
        self.space.collision_slop = 0.005

        ground = pymunk.Segment(self.space.static_body, (-50.0, -0.05), (200.0, -0.05), 0.05)
        ground.friction = 1.0
        ground.collision_type = _GROUND_TYPE
        self.space.add(ground)

        anchors, _, centers, shapes = design.geometry()
        n = design.n
        friction = jitter(0.2)
        torque = jitter(0.1)
        off = (p * 0.1 * float(rng.uniform(-1.0, 1.0)),
               0.03 - design.lowest_point() + p * 0.05 * float(rng.uniform(0.0, 1.0)))

        # Rigid groups: a welded beam shares its parent's body.
        self.group = []
        for i in range(n):
            self.group.append(self.group[design.parent[i]]
                              if design.kind[i] == BEAM_WELD else i)
        robot_filter = pymunk.ShapeFilter(group=1)
        self.bodies: dict[int, pymunk.Body] = {}
        self.local = []  # node centre in its body's local frame
        for i in range(n):
            g = self.group[i]
            if g == i:
                body = pymunk.Body()
                body.position = (centers[i][0] + off[0], centers[i][1] + off[1])
                self.bodies[i] = body
            body = self.bodies[g]
            origin = centers[g]
            kind, shape = design.kind[i], shapes[i]
            if shape[0] == "circle":
                ps = pymunk.Circle(body, shape[2],
                                   (shape[1][0] - origin[0], shape[1][1] - origin[1]))
            else:
                ps = pymunk.Poly(body, [(float(x - origin[0]), float(y - origin[1]))
                                        for x, y in shape[1]])
            ps.density = DENSITY
            ps.friction = (0.9 if kind == WHEEL else 0.4) * friction
            ps.filter = robot_filter
            ps.collision_type = i + 1
            self.local.append((centers[i][0] - origin[0], centers[i][1] - origin[1]))
            if g == i:
                self.space.add(body, ps)
            else:
                self.space.add(ps)

        self.motors: dict[int, pymunk.SimpleMotor] = {}
        for i in range(1, n):
            kind = design.kind[i]
            if kind == BEAM_WELD:
                continue
            a, b = self.bodies[self.group[design.parent[i]]], self.bodies[i]
            pivot = (anchors[i][0] + off[0], anchors[i][1] + off[1])
            self.space.add(pymunk.PivotJoint(a, b, pivot))
            if kind == WHEEL:
                motor = pymunk.SimpleMotor(a, b, 0.0)
                motor.max_force = WHEEL_TORQUE * torque
                self.space.add(motor)
                self.motors[i] = motor
            elif kind == BEAM_MOTOR:
                motor = pymunk.SimpleMotor(a, b, 0.0)
                motor.max_force = LIMB_TORQUE * torque
                self.space.add(motor, pymunk.RotaryLimitJoint(a, b, -LIMB_LIMIT, LIMB_LIMIT))
                self.motors[i] = motor
            else:
                stiffness, damping = SPRING_PARAMS[kind]
                self.space.add(
                    pymunk.DampedRotarySpring(a, b, 0.0, stiffness, damping),
                    pymunk.RotaryLimitJoint(a, b, -SPRING_LIMIT, SPRING_LIMIT))

        self.chassis = self.bodies[0]
        self.block = None
        if task == "push":
            block_x = 2.5 * jitter(0.1)
            self.goal_x = 7.0 * jitter(0.1)
            self.zone = 0.6
            self.block = pymunk.Body()
            self.block.position = (block_x, BLOCK_SIZE / 2 + 0.01)
            bs = pymunk.Poly.create_box(self.block, (BLOCK_SIZE, BLOCK_SIZE))
            bs.density = 0.6
            bs.friction = 0.6 * friction
            bs.collision_type = _BLOCK_TYPE
            self.space.add(self.block, bs)
        else:
            self.goal_x = 10.0 * jitter(0.1)
            self.zone = 0.75
        self.hurdle = None  # (left edge, right edge, height)
        if task == "hurdle":
            x0, height = 4.0 * jitter(0.1), HURDLE_HEIGHT * jitter(0.15)
            self.hurdle = (x0, x0 + HURDLE_WIDTH, height)
            step = pymunk.Poly(self.space.static_body, [
                (x0, -0.05), (x0 + HURDLE_WIDTH, -0.05),
                (x0 + HURDLE_WIDTH, height), (x0, height)])
            step.friction = 1.0
            step.collision_type = _GROUND_TYPE
            self.space.add(step)

        self.t = 0
        self.hold = 0
        self.done = False
        self.success = False
        self.exploded = False
        self.prev_action = np.zeros(N_MAX, dtype=np.float32)
        self.contact = np.zeros(N_MAX, dtype=np.float32)
        self.d0 = self.d = self._task_dist()
        self.gap0 = self.gap = self._gap()
        self.score = 0.0

    # -- task geometry ----------------------------------------------------
    def _task_dist(self) -> float:
        target = self.block if self.block is not None else self.chassis
        return abs(self.goal_x - target.position.x)

    def _gap(self) -> float:
        """Horizontal gap between the robot's front-most part and the block."""
        if self.block is None:
            return 0.0
        front = max(self.bodies[self.group[i]].local_to_world(self.local[i]).x
                    for i in range(self.design.n))
        return max(0.0, self.block.position.x - BLOCK_SIZE / 2 - front)

    def joint_angle(self, i: int) -> float:
        a = self.bodies[self.group[self.design.parent[i]]]
        return self.bodies[i].angle - a.angle

    def joint_speed(self, i: int) -> float:
        a = self.bodies[self.group[self.design.parent[i]]]
        return self.bodies[i].angular_velocity - a.angular_velocity

    # -- stepping ---------------------------------------------------------
    def step(self, action: np.ndarray):
        """Advance one control step. Returns (reward, done)."""
        assert not self.done
        cfg = self.cfg
        u = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0) * self.act_mask
        for i, motor in self.motors.items():
            if self.design.kind[i] == WHEEL:
                want = float(u[i]) * WHEEL_SPEED
            else:
                err = float(u[i]) * LIMB_RANGE - self.joint_angle(i)
                want = min(LIMB_SPEED, max(-LIMB_SPEED, LIMB_KP * err))
            motor.rate = MOTOR_SIGN * want
        for _ in range(SUBSTEPS):
            self.space.step(DT / SUBSTEPS)
        self.t += 1

        energy = sum(abs(float(u[i]) * self.joint_speed(i)) for i in self.motors)
        jitter = float(np.sum((u - self.prev_action) ** 2))
        self.prev_action = u
        reward = -cfg.w_energy * energy - cfg.w_jitter * jitter

        if self._unstable():
            self.exploded = True
            self.done = True
            self.score = -100.0
            return reward - cfg.explode_penalty, True

        d, gap = self._task_dist(), self._gap()
        reward += cfg.w_progress * (self.d - d) / self.d0
        if self.gap0 > 1e-6:
            reward += cfg.w_approach * (self.gap - gap) / self.gap0
        self.d, self.gap = d, gap

        self.hold = self.hold + 1 if d < self.zone else 0
        if self.hold >= cfg.hold_steps:
            self.success = True
            self.done = True
            reward += cfg.success_bonus
        elif self.t >= cfg.max_steps:
            self.done = True
        if self.done:
            progress = min(1.0, max(-1.0, 1.0 - d / self.d0))
            # Success is worth 50, plus up to 50 more for finishing early.
            bonus = 50.0 + 50.0 * (1.0 - self.t / cfg.max_steps) if self.success else 0.0
            self.score = 100.0 * progress + bonus
        return reward, self.done

    def _unstable(self) -> bool:
        bodies = list(self.bodies.values())
        if self.block is not None:
            bodies.append(self.block)
        for body in bodies:
            v, w, pos = body.velocity, body.angular_velocity, body.position
            vals = (v.x, v.y, w, pos.x, pos.y)
            if not all(math.isfinite(x) for x in vals):
                return True
            if abs(v.x) > MAX_SPEED or abs(v.y) > MAX_SPEED or abs(w) > MAX_SPIN:
                return True
            if abs(pos.y) > 20.0:
                return True
        return False

    # -- observation ------------------------------------------------------
    def _update_contacts(self):
        contact = self.contact
        contact[:] = 0.0

        def visit(arbiter):
            a, b = arbiter.shapes
            ta, tb = a.collision_type, b.collision_type
            if 1 <= ta <= N_MAX and tb >= _GROUND_TYPE:
                contact[ta - 1] = 1.0
            elif 1 <= tb <= N_MAX and ta >= _GROUND_TYPE:
                contact[tb - 1] = 1.0

        for body in self.bodies.values():
            body.each_arbiter(visit)

    def obs(self) -> np.ndarray:
        """Float32 [N_MAX, OBS_DIM]: per-node dynamics + design + task state."""
        self._update_contacts()
        design, ch = self.design, self.chassis
        out = np.zeros((N_MAX, OBS_DIM), dtype=np.float32)
        cx, cy = ch.position
        sub_dt = DT / SUBSTEPS
        for i in range(design.n):
            body = self.bodies[self.group[i]]
            pos = body.local_to_world(self.local[i])
            vel = body.velocity_at_local_point(self.local[i])
            kind = design.kind[i]
            q = qd = tau = 0.0
            if i > 0 and kind != BEAM_WELD:
                qd = self.joint_speed(i)
                if kind != WHEEL:
                    q = self.joint_angle(i)
                if i in self.motors:
                    motor = self.motors[i]
                    tau = motor.impulse / sub_dt / max(motor.max_force, 1e-6)
            out[i, :DYN_DIM] = (
                math.sin(q), math.cos(q), qd / 10.0,
                math.sin(body.angle), math.cos(body.angle),
                (pos.x - cx) / 2.0, (pos.y - cy) / 2.0,
                vel.x / 5.0, vel.y / 5.0,
                self.contact[i], self.prev_action[i], tau,
            )
        out[:, DYN_DIM:DYN_DIM + STATIC_DIM] = self.static

        g = np.zeros(GLOB_DIM, dtype=np.float32)
        g[0] = cy / 2.0
        g[1], g[2] = math.sin(ch.angle), math.cos(ch.angle)
        g[3], g[4] = ch.velocity.x / 5.0, ch.velocity.y / 5.0
        g[5] = ch.angular_velocity / 10.0
        g[6] = (self.goal_x - cx) / 10.0
        if self.block is not None:
            bx, by = self.block.position
            g[7], g[8] = (bx - cx) / 5.0, (by - cy) / 2.0
            g[9], g[10] = self.block.velocity.x / 5.0, self.block.velocity.y / 5.0
            g[11] = 1.0
        if self.hurdle is not None:
            g[12], g[13] = (self.hurdle[0] - cx) / 5.0, self.hurdle[2]
        g[14 + TASKS.index(self.task)] = 1.0
        g[17] = 1.0 - self.t / self.cfg.max_steps
        out[:design.n, DYN_DIM + STATIC_DIM:] = g
        np.clip(out, -5.0, 5.0, out=out)
        return out

    # -- rendering --------------------------------------------------------
    def snapshot(self) -> dict:
        """World-space outlines of everything, for drawing."""
        _, _, centers, shapes = self.design.geometry()
        parts = []
        for i in range(self.design.n):
            g = self.group[i]
            body, origin = self.bodies[g], centers[g]
            kind, shape = self.design.kind[i], shapes[i]
            if shape[0] == "circle":
                c = body.local_to_world(self.local[i])
                parts.append({"kind": kind, "circle": (c.x, c.y, shape[2]),
                              "angle": body.angle})
            else:
                verts = [body.local_to_world((float(x - origin[0]), float(y - origin[1])))
                         for x, y in shape[1]]
                parts.append({"kind": kind, "poly": [(v.x, v.y) for v in verts]})
        snap = {"parts": parts, "goal": (self.goal_x, self.zone), "t": self.t,
                "hurdle": self.hurdle}
        if self.block is not None:
            h = BLOCK_SIZE / 2
            snap["block"] = [tuple(self.block.local_to_world(c))
                             for c in ((-h, -h), (h, -h), (h, h), (-h, h))]
        return snap
