"""Shared command-line options and result handling for the motion scenarios."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .controller import ControlConfig
from .grsim import GrSimConfig, GrSimLink
from .metrics import ResultWriter
from .offline import OfflineConfig, OfflineSim
from .session import Session
from .trajectory import Limits

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results" / "motion"


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("simulator")
    g.add_argument("--offline", action="store_true",
                   help="use the built-in stand-in simulator instead of grSim (results labelled 'offline')")
    g.add_argument("--vision-port", type=int, default=10020, help="grSim vision multicast port")
    g.add_argument("--control-port", type=int, default=10300,
                   help="grSim simulation control port (blue = +1, yellow = +2)")
    g.add_argument("--team", choices=("blue", "yellow"), default="blue", help="team we control")
    g = p.add_argument_group("run")
    g.add_argument("--trials", type=int, default=3, help="repetitions")
    g.add_argument("--seed", type=int, default=1, help="random seed for start jitter and layouts")
    g.add_argument("--vmax", type=float, default=Limits().vmax, help="speed limit for planning (m/s)")
    g.add_argument("--acc", type=float, default=Limits().acc, help="acceleration/braking limit for planning (m/s^2)")
    g.add_argument("--out", type=Path, default=RESULTS_ROOT, help="results folder")
    g.add_argument("--no-plot", action="store_true", help="skip the PNG plots")
    return p


def control_config(args) -> ControlConfig:
    base = ControlConfig()
    lim = Limits(args.vmax, args.acc, args.acc, base.limits.wmax, base.limits.alpha)
    return ControlConfig(limits=lim, kp_pos=base.kp_pos, kp_theta=base.kp_theta, latency=base.latency,
                         lead=base.lead, replan_error=base.replan_error, replan_period=base.replan_period,
                         max_correction=base.max_correction, tolerance=base.tolerance)


def open_session(args) -> Session:
    if args.offline:
        backend = OfflineSim(OfflineConfig(seed=args.seed))
    else:
        backend = GrSimLink(GrSimConfig.with_base_ports(args.vision_port, args.control_port))
    return Session(backend, team=args.team)


def trial_row(trial: int, summary: dict, **extra) -> dict:
    """Flatten a run summary into one CSV row per robot."""
    rows = []
    for rid, r in summary["robots"].items():
        rows.append({"trial": trial, "robot": rid, "backend": summary["backend"], "success": summary["success"],
                     **extra, **{k: v for k, v in r.items() if k != "note"}})
    return rows


def report(writer: ResultWriter, scenario: str, args, rows: list[dict], summaries: list[dict], **meta) -> None:
    """Write trials.csv + summary.json and print a short console summary."""
    writer.table(rows)
    ok = sum(s["success"] for s in summaries)
    agg = {
        "scenario": scenario,
        "backend": summaries[0]["backend"] if summaries else None,
        "trials": len(summaries),
        "successes": ok,
        "contacts_total": sum(s["contacts"] for s in summaries),
        "parameters": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        **meta,
        "runs": summaries,
    }
    for key in ("time_s", "track_rms_m", "final_pos_err_m", "overshoot_m", "max_speed_mps", "min_clearance_m"):
        vals = [r[key] for r in rows if r.get(key) is not None and not (isinstance(r[key], float) and math.isnan(r[key]))]
        if vals:
            vals.sort()
            agg[f"{key}_median"] = vals[len(vals) // 2]
            agg[f"{key}_worst"] = vals[0] if key == "min_clearance_m" else vals[-1]
    writer.summary(agg)
    label = "grSim" if agg["backend"] == "grsim" else "OFFLINE stand-in (not grSim)"
    print(f"\n{scenario}: {ok}/{len(summaries)} trials succeeded  [{label}]")
    for key in ("time_s", "track_rms_m", "final_pos_err_m", "overshoot_m", "max_speed_mps", "min_clearance_m"):
        if f"{key}_median" in agg:
            print(f"  {key:<18} median {agg[f'{key}_median']:<8} worst {agg[f'{key}_worst']}")
    print(f"  contacts           {agg['contacts_total']}")
    print(f"  results            {writer.dir}")


def dump(obj) -> str:
    return json.dumps(obj, indent=2, default=str)
