"""Robot design graphs: part vocabulary, rest-pose geometry, validity masks.

A design is a tree rooted at the chassis (node 0). Every other node is one
part attached to a slot of its parent. All geometry is expressed in the rest
pose, with the chassis centred at the origin and unrotated.
"""
from __future__ import annotations

import math

import numpy as np

N_MAX = 8  # maximum parts per robot, chassis included
MAX_SLOTS = 6

CHASSIS, WHEEL, BEAM_WELD, BEAM_MOTOR, SPRING_SOFT, SPRING_STIFF = range(6)
N_KINDS = 6
N_BUILD_KINDS = 5  # buildable kinds are 1..5; builder action index = kind - 1
N_SCALES = 3
KIND_NAMES = ["chassis", "wheel", "beam_weld", "beam_motor", "spring_soft", "spring_stiff"]

BEAM_LEN = (0.4, 0.6, 0.9)
BEAM_THICK = 0.1
WHEEL_R = (0.2, 0.3, 0.45)
CHASSIS_HALF = (0.5, 0.2)
MAX_WHEELS = 4
# Parts may interpenetrate by this much (sibling beams sharing a joint do).
OVERLAP_TOL = 0.06

_PI = math.pi
# (local point, outward direction) for each chassis slot:
# front, rear, top, bottom, bottom-front, bottom-rear
CHASSIS_SLOTS = (
    ((0.5, 0.0), 0.0),
    ((-0.5, 0.0), _PI),
    ((0.0, 0.2), _PI / 2),
    ((0.0, -0.2), -_PI / 2),
    ((0.4, -0.2), -_PI / 2),
    ((-0.4, -0.2), -_PI / 2),
)
# (fraction along the beam, direction relative to the beam) for each beam slot
BEAM_SLOTS = (
    (1.0, 0.0),
    (1.0, _PI / 2),
    (1.0, -_PI / 2),
    (0.5, _PI / 2),
    (0.5, -_PI / 2),
)

STATIC_DIM = N_KINDS + N_SCALES + MAX_SLOTS + 10


def is_beam(kind: int) -> bool:
    return kind >= BEAM_WELD


def is_actuated(kind: int) -> bool:
    return kind in (WHEEL, BEAM_MOTOR)


def n_slots(kind: int) -> int:
    if kind == CHASSIS:
        return len(CHASSIS_SLOTS)
    if kind == WHEEL:
        return 0
    return len(BEAM_SLOTS)


# ---------------------------------------------------------------- geometry --

def box_verts(center, angle, hx, hy) -> np.ndarray:
    """Counter-clockwise corners of an oriented box."""
    c, s = math.cos(angle), math.sin(angle)
    out = np.empty((4, 2))
    for i, (x, y) in enumerate(((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))):
        out[i, 0] = center[0] + c * x - s * y
        out[i, 1] = center[1] + s * x + c * y
    return out


def _poly_poly_depth(a: np.ndarray, b: np.ndarray) -> float:
    depth = math.inf
    for poly in (a, b):
        edges = np.roll(poly, -1, axis=0) - poly
        for ex, ey in edges:
            norm = math.hypot(ex, ey)
            nx, ny = ey / norm, -ex / norm
            pa = a[:, 0] * nx + a[:, 1] * ny
            pb = b[:, 0] * nx + b[:, 1] * ny
            overlap = min(pa.max(), pb.max()) - max(pa.min(), pb.min())
            if overlap <= 0:
                return 0.0
            depth = min(depth, overlap)
    return depth


def _circle_poly_depth(c, r: float, poly: np.ndarray) -> float:
    inside = True
    max_sd = -math.inf
    min_dist = math.inf
    for i in range(len(poly)):
        px, py = poly[i]
        qx, qy = poly[(i + 1) % len(poly)]
        ex, ey = qx - px, qy - py
        length = math.hypot(ex, ey)
        sd = ((c[0] - px) * ey - (c[1] - py) * ex) / length  # outward normal
        if sd > 0:
            inside = False
        max_sd = max(max_sd, sd)
        t = ((c[0] - px) * ex + (c[1] - py) * ey) / (length * length)
        t = min(1.0, max(0.0, t))
        min_dist = min(min_dist, math.hypot(c[0] - px - t * ex, c[1] - py - t * ey))
    if inside:
        return r - max_sd
    return max(0.0, r - min_dist)


def overlap_depth(a, b) -> float:
    """Penetration depth of two shapes; 0 when they are disjoint.

    A shape is ("circle", centre, radius) or ("poly", vertices).
    """
    if a[0] == "circle" and b[0] == "circle":
        d = math.hypot(a[1][0] - b[1][0], a[1][1] - b[1][1])
        return max(0.0, a[2] + b[2] - d)
    if a[0] == "circle":
        return _circle_poly_depth(a[1], a[2], b[1])
    if b[0] == "circle":
        return _circle_poly_depth(b[1], b[2], a[1])
    return _poly_poly_depth(a[1], b[1])


def _part_pose(kind: int, scale: int, anchor, angle: float):
    """Rest-pose (centre, shape) of a part attached at `anchor` facing `angle`."""
    if kind == WHEEL:
        center = (anchor[0], anchor[1])
        return center, ("circle", center, WHEEL_R[scale])
    length = BEAM_LEN[scale]
    center = (anchor[0] + 0.5 * length * math.cos(angle),
              anchor[1] + 0.5 * length * math.sin(angle))
    return center, ("poly", box_verts(center, angle, length / 2, BEAM_THICK / 2))


# ------------------------------------------------------------------ design --

class Design:
    """An immutable robot design. Node 0 is always the chassis."""

    def __init__(self, parent=(-1,), slot=(-1,), kind=(CHASSIS,), scale=(0,)):
        self.parent = tuple(int(v) for v in parent)
        self.slot = tuple(int(v) for v in slot)
        self.kind = tuple(int(v) for v in kind)
        self.scale = tuple(int(v) for v in scale)
        self._geom = None
        self._key = None
        self._valid = None

    def __reduce__(self):
        return (Design, (self.parent, self.slot, self.kind, self.scale))

    def __len__(self):
        return len(self.kind)

    def __eq__(self, other):
        return isinstance(other, Design) and self.key() == other.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        parts = [f"{KIND_NAMES[k]}{s}@{p}.{sl}" for p, sl, k, s in
                 list(zip(self.parent, self.slot, self.kind, self.scale))[1:]]
        return "Design(" + ", ".join(parts) + ")"

    @property
    def n(self) -> int:
        return len(self.kind)

    def children(self, i: int):
        return [j for j in range(self.n) if self.parent[j] == i]

    def key(self):
        """Canonical form: independent of the order parts were added in."""
        if self._key is None:
            def rec(i):
                kids = sorted((self.slot[j], rec(j)) for j in self.children(i))
                return (self.kind[i], self.scale[i], tuple(kids))
            self._key = rec(0)
        return self._key

    # -- geometry ---------------------------------------------------------
    def geometry(self):
        """Per-node rest pose: anchors, angles, centres and collision shapes."""
        if self._geom is None:
            anchors, angles, centers, shapes = [], [], [], []
            for i in range(self.n):
                if i == 0:
                    anchor, angle, center = (0.0, 0.0), 0.0, (0.0, 0.0)
                    shape = ("poly", box_verts(center, 0.0, *CHASSIS_HALF))
                else:
                    p = self.parent[i]
                    anchor, angle = _slot_pose(self.kind[p], self.scale[p],
                                               anchors[p], angles[p], self.slot[i])
                    center, shape = _part_pose(self.kind[i], self.scale[i], anchor, angle)
                anchors.append(anchor)
                angles.append(angle)
                centers.append(center)
                shapes.append(shape)
            self._geom = (anchors, angles, centers, shapes)
        return self._geom

    def slot_pose(self, i: int, s: int):
        anchors, angles, _, _ = self.geometry()
        return _slot_pose(self.kind[i], self.scale[i], anchors[i], angles[i], s)

    def free_slots(self, i: int):
        used = {self.slot[j] for j in self.children(i)}
        return [s for s in range(n_slots(self.kind[i])) if s not in used]

    def lowest_point(self) -> float:
        _, _, _, shapes = self.geometry()
        low = math.inf
        for shape in shapes:
            if shape[0] == "circle":
                low = min(low, shape[1][1] - shape[2])
            else:
                low = min(low, float(shape[1][:, 1].min()))
        return low

    # -- construction -----------------------------------------------------
    def valid_mask(self) -> np.ndarray:
        """Bool [N_MAX, MAX_SLOTS, N_BUILD_KINDS, N_SCALES] of legal additions."""
        if self._valid is None:
            valid = np.zeros((N_MAX, MAX_SLOTS, N_BUILD_KINDS, N_SCALES), dtype=bool)
            if self.n < N_MAX:
                _, _, _, shapes = self.geometry()
                wheels_ok = sum(k == WHEEL for k in self.kind) < MAX_WHEELS
                for i in range(self.n):
                    for s in self.free_slots(i):
                        anchor, angle = self.slot_pose(i, s)
                        for sc in range(N_SCALES):
                            for kind in (WHEEL, BEAM_WELD):
                                if kind == WHEEL and not wheels_ok:
                                    continue
                                _, shape = _part_pose(kind, sc, anchor, angle)
                                clear = all(
                                    overlap_depth(shape, shapes[j]) <= OVERLAP_TOL
                                    for j in range(self.n) if j != i)
                                if not clear:
                                    continue
                                if kind == WHEEL:
                                    valid[i, s, WHEEL - 1, sc] = True
                                else:
                                    valid[i, s, BEAM_WELD - 1:, sc] = True
            valid.setflags(write=False)
            self._valid = valid
        return self._valid

    def can_add(self, parent: int, slot: int, kind: int, scale: int) -> bool:
        if not (0 <= parent < self.n and 0 <= slot < MAX_SLOTS):
            return False
        if not (1 <= kind < N_KINDS and 0 <= scale < N_SCALES):
            return False
        return bool(self.valid_mask()[parent, slot, kind - 1, scale])

    def add(self, parent: int, slot: int, kind: int, scale: int) -> "Design":
        if not self.can_add(parent, slot, kind, scale):
            raise ValueError(f"illegal attachment {(parent, slot, kind, scale)} on {self}")
        return Design(self.parent + (parent,), self.slot + (slot,),
                      self.kind + (kind,), self.scale + (scale,))

    def nodes(self):
        """(parent, slot, kind, scale) for every non-root node, in build order."""
        return list(zip(self.parent, self.slot, self.kind, self.scale))[1:]

    @staticmethod
    def from_nodes(nodes) -> "Design | None":
        """Rebuild from a node list; None if any attachment is illegal."""
        design = Design()
        for parent, slot, kind, scale in nodes:
            if not design.can_add(parent, slot, kind, scale):
                return None
            design = design.add(parent, slot, kind, scale)
        return design

    # -- summaries --------------------------------------------------------
    def n_actuators(self) -> int:
        return sum(is_actuated(k) for k in self.kind)

    def descriptor(self):
        """Archive cell: (parts added, wheels, motor limbs, has spring)."""
        wheels = sum(k == WHEEL for k in self.kind)
        limbs = min(3, sum(k == BEAM_MOTOR for k in self.kind))
        spring = int(any(k in (SPRING_SOFT, SPRING_STIFF) for k in self.kind))
        return (self.n - 1, wheels, limbs, spring)

    def depth(self, i: int) -> int:
        d = 0
        while self.parent[i] >= 0:
            i = self.parent[i]
            d += 1
        return d

    def static_features(self) -> np.ndarray:
        """Float32 [N_MAX, STATIC_DIM] per-node description of the design."""
        anchors, angles, centers, _ = self.geometry()
        out = np.zeros((N_MAX, STATIC_DIM), dtype=np.float32)
        for i in range(self.n):
            k, sc = self.kind[i], self.scale[i]
            out[i, k] = 1.0
            out[i, N_KINDS + sc] = 1.0
            if i > 0:
                out[i, N_KINDS + N_SCALES + self.slot[i]] = 1.0
            o = N_KINDS + N_SCALES + MAX_SLOTS
            size = 0.5 if k == CHASSIS else (WHEEL_R[sc] if k == WHEEL else BEAM_LEN[sc])
            out[i, o:o + 10] = (
                anchors[i][0], anchors[i][1], centers[i][0], centers[i][1],
                math.sin(angles[i]), math.cos(angles[i]),
                self.depth(i) / N_MAX, float(is_actuated(k)), size,
                len(self.free_slots(i)) / MAX_SLOTS,
            )
        return out

    def node_mask(self) -> np.ndarray:
        mask = np.zeros(N_MAX, dtype=bool)
        mask[:self.n] = True
        return mask

    def act_mask(self) -> np.ndarray:
        mask = np.zeros(N_MAX, dtype=bool)
        for i, k in enumerate(self.kind):
            mask[i] = is_actuated(k)
        return mask

    def tree_dist(self) -> np.ndarray:
        """Int64 [N_MAX, N_MAX] hop distance along the tree (0 for padding)."""
        dist = np.zeros((N_MAX, N_MAX), dtype=np.int64)
        paths = []
        for i in range(self.n):
            path, j = [], i
            while j >= 0:
                path.append(j)
                j = self.parent[j]
            paths.append(path)
        for i in range(self.n):
            up_i = {node: d for d, node in enumerate(paths[i])}
            for j in range(i + 1, self.n):
                for d, node in enumerate(paths[j]):
                    if node in up_i:
                        dist[i, j] = dist[j, i] = d + up_i[node]
                        break
        return dist


def _slot_pose(kind: int, scale: int, anchor, angle: float, s: int):
    if kind == CHASSIS:
        (px, py), direction = CHASSIS_SLOTS[s]
        return (px, py), direction
    frac, rel = BEAM_SLOTS[s]
    length = BEAM_LEN[scale] * frac
    return ((anchor[0] + length * math.cos(angle), anchor[1] + length * math.sin(angle)),
            angle + rel)


# ---------------------------------------------------------------- sampling --

def random_design(rng: np.random.Generator, n_parts: int | None = None,
                  require_actuator: bool = True) -> Design:
    """Uniformly random legal additions until `n_parts` parts (chassis included)."""
    for _ in range(200):
        target = int(rng.integers(2, N_MAX + 1)) if n_parts is None else n_parts
        design = Design()
        while design.n < target:
            options = np.argwhere(design.valid_mask())
            if len(options) == 0:
                break
            p, s, k, sc = options[rng.integers(len(options))]
            design = design.add(int(p), int(s), int(k) + 1, int(sc))
        if design.n >= 2 and (design.n_actuators() > 0 or not require_actuator):
            return design
    raise RuntimeError("could not sample a design")


def mutate(design: Design, rng: np.random.Generator) -> Design:
    """One random edit: add a part, remove a leaf, or change a part's kind/scale."""
    for _ in range(50):
        op = rng.integers(3)
        nodes = design.nodes()
        if op == 0 and design.n < N_MAX:
            options = np.argwhere(design.valid_mask())
            if len(options):
                p, s, k, sc = options[rng.integers(len(options))]
                return design.add(int(p), int(s), int(k) + 1, int(sc))
        elif op == 1 and design.n > 2:
            leaves = [i for i in range(1, design.n) if not design.children(i)]
            gone = int(leaves[rng.integers(len(leaves))])
            kept = []
            for idx, (p, s, k, sc) in enumerate(nodes, start=1):
                if idx != gone:
                    kept.append((p - (p > gone), s, k, sc))
            out = Design.from_nodes(kept)
            if out is not None:
                return out
        elif op == 2 and nodes:
            idx = int(rng.integers(len(nodes)))
            p, s, k, sc = nodes[idx]
            if rng.random() < 0.5:
                sc = int(rng.integers(N_SCALES))
            else:
                k = int(rng.integers(1, N_KINDS))
            nodes[idx] = (p, s, k, sc)
            out = Design.from_nodes(nodes)
            if out is not None and out.key() != design.key():
                return out
    return design
