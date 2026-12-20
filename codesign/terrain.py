"""Static terrain for each task: floor boxes, pits and ceilings.

A terrain is a list of axis-aligned boxes. Floor boxes reach down to a deep
base; their `top` is the walking surface. Ceiling boxes hang from above; their
`bottom` is the clearance. Pits are spans with no floor box except one deep
below, so a robot that falls in cannot climb out.
"""
from __future__ import annotations

from dataclasses import dataclass, field

FLOOR_BASE = -3.0
PIT_FLOOR = -1.0
CEIL_THICK = 2.0
WORLD = (-50.0, 200.0)
NO_CEILING = 3.0  # clearance reported where there is no ceiling

HURDLE_HEIGHT = 0.45  # small and mid wheels cannot climb this
HURDLE_WIDTH = 0.8
GAP_X, GAP_WIDTH = 4.0, 1.1
TUNNEL_X, TUNNEL_LEN, TUNNEL_CLEAR = 3.0, 4.0, 0.62
STAIR_X, STAIR_RISE, STAIR_TREAD, STAIR_STEPS = 3.5, 0.18, 0.9, 4
COURSE_GAP_X, COURSE_GAP_WIDTH = 2.5, 1.0
COURSE_TUNNEL_X, COURSE_TUNNEL_LEN = 5.0, 3.0


@dataclass
class Terrain:
    floors: list = field(default_factory=list)  # (x0, x1, top)
    ceilings: list = field(default_factory=list)  # (x0, x1, bottom)

    def ground_at(self, x: float) -> float:
        tops = [top for x0, x1, top in self.floors if x0 <= x < x1]
        return max(tops) if tops else PIT_FLOOR

    def ceiling_at(self, x: float) -> float:
        bottoms = [b for x0, x1, b in self.ceilings if x0 <= x < x1]
        return min(bottoms) if bottoms else NO_CEILING

    def boxes(self):
        """(x0, y0, x1, y1) of every solid box, floors first."""
        out = [(x0, FLOOR_BASE, x1, top) for x0, x1, top in self.floors]
        out += [(x0, b, x1, b + CEIL_THICK) for x0, x1, b in self.ceilings]
        return out


def _carve(floors: list, x0: float, x1: float) -> list:
    """Remove ground-level floor between x0 and x1 and put a deep pit there."""
    out = []
    for a0, a1, top in floors:
        if a1 <= x0 or a0 >= x1:
            out.append((a0, a1, top))
            continue
        if a0 < x0:
            out.append((a0, x0, top))
        if a1 > x1:
            out.append((x1, a1, top))
    return out + [(x0, x1, PIT_FLOOR)]


def make_terrain(task: str, jitter) -> Terrain:
    """Terrain for `task`; `jitter(scale)` returns 1 + a random relative error."""
    lo, hi = WORLD
    t = Terrain([(lo, hi, 0.0)])
    if task in ("locomote", "push"):
        return t
    if task == "hurdle":
        x0, height = 4.0 * jitter(0.1), HURDLE_HEIGHT * jitter(0.15)
        t.floors.append((x0, x0 + HURDLE_WIDTH, height))
    elif task == "gap":
        x0, width = GAP_X * jitter(0.1), GAP_WIDTH * jitter(0.1)
        t.floors = _carve(t.floors, x0, x0 + width)
    elif task == "tunnel":
        x0, clear = TUNNEL_X * jitter(0.1), TUNNEL_CLEAR * jitter(0.05)
        t.ceilings.append((x0, x0 + TUNNEL_LEN, clear))
    elif task == "stairs":
        x0, rise = STAIR_X * jitter(0.1), STAIR_RISE * jitter(0.1)
        for k in range(STAIR_STEPS):
            # Steps go up; the top landing reaches past the goal.
            end = x0 + (k + 1) * STAIR_TREAD if k < STAIR_STEPS - 1 else hi
            t.floors.append((x0 + k * STAIR_TREAD, end, (k + 1) * rise))
    elif task == "course":
        # A gap wants a long wheelbase or big wheels; the tunnel after it
        # rules out big wheels. Under the scripted controller in calibrate.py
        # no body with one or two added parts succeeds on every seed; a
        # five-part long car does.
        g0, width = COURSE_GAP_X * jitter(0.05), COURSE_GAP_WIDTH * jitter(0.1)
        t.floors = _carve(t.floors, g0, g0 + width)
        c0, clear = COURSE_TUNNEL_X * jitter(0.05), TUNNEL_CLEAR * jitter(0.05)
        t.ceilings.append((c0, c0 + COURSE_TUNNEL_LEN, clear))
    else:
        raise ValueError(task)
    return t
