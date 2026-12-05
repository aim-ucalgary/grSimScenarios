"""Per-cycle logging, per-robot metrics, and result files.

Metric definitions (all computed from the filtered vision state):

* ``arrived`` / ``time_s``      goal reached within tolerance (see ``Tolerance``) and when
* ``final_pos_err_m``           distance to the goal at the end of the run
* ``final_theta_err_deg``       heading error at the end of the run
* ``track_rms_m`` / ``track_max_m``
                                distance between the robot and its planned reference
                                position while moving (how well the plan is executed)
* ``overshoot_m``               furthest the robot went past the goal along the
                                start-to-goal direction
* ``max_speed_mps``             highest measured speed
* ``min_clearance_m``           smallest gap to any other robot (surface to surface)
* ``contacts``                  number of times the robot touched another robot
* ``plan_p50_ms`` / ``plan_max_ms``  planner time when a plan was made
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .planner import ROBOT_RADIUS


@dataclass
class RunLog:
    """Everything that happened in one run, one row per robot per cycle."""

    backend: str
    rows: list = field(default_factory=list)
    starts: dict = field(default_factory=dict)        # robot id -> (x, y) at the start
    goals: dict = field(default_factory=dict)         # robot id -> (x, y, theta)
    arrived_at: dict = field(default_factory=dict)    # robot id -> time (s from start) of arrival
    cycles: int = 0
    overruns: int = 0                                  # cycles that started > 1 period late
    duration_s: float = 0.0
    missing_cycles: int = 0                            # cycles in which a robot was not seen

    def add(self, row: dict) -> None:
        self.rows.append(row)

    def series(self, rid: int) -> dict:
        rows = [r for r in self.rows if r["id"] == rid]
        if not rows:
            return {}
        return {k: np.array([r[k] for r in rows]) for k in rows[0] if k not in ("plan_kind",)} | \
            {"plan_kind": [r["plan_kind"] for r in rows]}


def summarize(log: RunLog) -> dict:
    """Per-robot metrics plus team totals."""
    robots = {}
    ids = sorted(log.goals)
    contacts_total = 0
    for rid in ids:
        s = log.series(rid)
        if not s:
            robots[rid] = {"arrived": False, "note": "never seen by vision"}
            continue
        gx, gy, gth = log.goals[rid]
        sx, sy = log.starts.get(rid, (s["x"][0], s["y"][0]))
        pos = np.stack((s["x"], s["y"]), axis=-1)
        moving = np.hypot(s["vx"], s["vy"]) > 0.05
        err = s["track_err"][moving] if moving.any() else np.zeros(1)
        u = np.array([gx - sx, gy - sy])
        L = np.hypot(*u)
        overshoot = 0.0
        if L > 1e-3:
            overshoot = max(0.0, float(np.max((pos - [gx, gy]) @ (u / L))))
        clear = s["clearance"][np.isfinite(s["clearance"])]
        touching = s["clearance"] < 0.0
        contacts = int(np.sum(touching[1:] & ~touching[:-1]) + (touching[0] if len(touching) else 0))
        contacts_total += contacts
        plan_ms = s["plan_ms"][s["replanned"] > 0] if "replanned" in s else np.array([])
        robots[rid] = {
            "arrived": rid in log.arrived_at,
            "time_s": round(log.arrived_at[rid], 3) if rid in log.arrived_at else None,
            "final_pos_err_m": round(float(np.hypot(s["x"][-1] - gx, s["y"][-1] - gy)), 4),
            "final_theta_err_deg": round(math.degrees(abs((s["theta"][-1] - gth + math.pi) % (2 * math.pi) - math.pi)), 2),
            "track_rms_m": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "track_max_m": round(float(np.max(err)), 4),
            "overshoot_m": round(overshoot, 4),
            "max_speed_mps": round(float(np.max(np.hypot(s["vx"], s["vy"]))), 3),
            "min_clearance_m": round(float(clear.min()), 4) if len(clear) else None,
            "contacts": contacts,
            "plan_p50_ms": round(float(np.median(plan_ms)), 2) if len(plan_ms) else None,
            "plan_max_ms": round(float(np.max(plan_ms)), 2) if len(plan_ms) else None,
            "fallback_cycles": int(sum(k in ("fallback", "brake") for k in s["plan_kind"])),
        }
    all_arrived = all(r.get("arrived") for r in robots.values())
    return {
        "backend": log.backend,
        "success": bool(all_arrived and contacts_total == 0),
        "all_arrived": all_arrived,
        "contacts": contacts_total,
        "duration_s": round(log.duration_s, 3),
        "team_time_s": round(max(log.arrived_at.values()), 3) if all_arrived and log.arrived_at else None,
        "cycles": log.cycles,
        "overrun_cycles": log.overruns,
        "missing_cycles": log.missing_cycles,
        "robots": robots,
    }


# ---------------------------------------------------------------- result files
class ResultWriter:
    """Writes results under ``<root>/<scenario>/<timestamp>/``."""

    def __init__(self, root: Path, scenario: str) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = Path(root) / scenario / stamp
        self.dir.mkdir(parents=True, exist_ok=True)

    def trace(self, log: RunLog, name: str) -> Path:
        path = self.dir / f"{name}_trace.csv"
        if log.rows:
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(log.rows[0]))
                w.writeheader()
                w.writerows(log.rows)
        return path

    def summary(self, data: dict, name: str = "summary") -> Path:
        path = self.dir / f"{name}.json"
        path.write_text(json.dumps(data, indent=2, default=_jsonable))
        return path

    def table(self, rows: list[dict], name: str = "trials") -> Path:
        path = self.dir / f"{name}.csv"
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
        return path

    def plot(self, log: RunLog, name: str, obstacles=(), title: str = "") -> Path | None:
        """Planned-vs-driven paths plus speed and tracking error over time (needs matplotlib)."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return None
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
        ax.set_aspect("equal")
        ax.add_patch(plt.Rectangle((-4.5, -3.0), 9.0, 6.0, fill=False, lw=1, ec="0.6"))
        for o in obstacles:
            ax.add_patch(plt.Circle((o[0], o[1]), o[2] if len(o) > 2 else ROBOT_RADIUS, color="#f2a600", alpha=0.8))
        for rid in sorted(log.goals):
            s = log.series(rid)
            if not s:
                continue
            line, = ax.plot(s["x"], s["y"], lw=1.8, label=f"robot {rid} driven")
            ax.plot(s["ref_x"], s["ref_y"], ls="--", lw=1, color=line.get_color(), alpha=0.7)
            gx, gy, _ = log.goals[rid]
            ax.plot([gx], [gy], marker="x", ms=9, mew=2, color=line.get_color())
            t = s["t"] - s["t"][0]
            ax2.plot(t, np.hypot(s["vx"], s["vy"]), color=line.get_color(), lw=1.5)
            ax2.plot(t, s["track_err"] * 10, color=line.get_color(), lw=1, ls=":")
        ax.set_xlim(-4.8, 4.8)
        ax.set_ylim(-3.3, 3.3)
        ax.set_title(title or name)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.legend(loc="upper right", fontsize=8)
        ax2.set_xlabel("time (s)")
        ax2.set_ylabel("speed (m/s) — solid;  tracking error ×10 (m) — dotted")
        ax2.grid(alpha=0.3)
        fig.text(0.01, 0.01, "dashed = planned reference, solid = driven (vision)", fontsize=8, color="0.4")
        fig.tight_layout()
        path = self.dir / f"{name}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return path


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
