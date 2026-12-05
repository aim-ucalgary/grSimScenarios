# `motion`: movement for grSim scenarios

Time-optimal movement and obstacle avoidance for robots in grSim, packaged so
any scenario can drive robots with a few lines:

```python
from motion import GrSimLink, Pose, Session, move_to, summarize

with Session(GrSimLink(), "blue") as s:             # grSim on this machine, default ports
    s.place({0: Pose(-3.0, 0.0)})                    # teleport, wait until vision sees it at rest
    log = move_to(s, 0, Pose(3.0, 1.0, 1.57))        # drive there, avoiding every other robot
    print(summarize(log)["robots"][0])               # time, final error, tracking error, ...
```

No grSim on your laptop? Use `OfflineSim()` instead of `GrSimLink()`: a small
stand-in simulator with the same interface (results are labelled "offline").

Requirements: Python 3.10+, `numpy`; `matplotlib` for plots (optional). No
generated protobuf code is needed; the few messages used are encoded by hand
in `wire.py` and checked against the official generated classes in the tests.

## What it does

| Piece | How |
|---|---|
| Trajectory | Bang-bang (time-optimal) profiles: 1D with separate accelerate/brake limits, 2D synchronised by splitting the limits between the axes (bisection on the split angle), heading as a separate 1D profile. Can end at a given velocity, which is how waypoints are passed without stopping. |
| Obstacle avoidance | Hybrid planner. Try the direct trajectory first. If it collides: sample intermediate targets (12 directions × 3 distances, plus sideways offsets and the previous choice), each "head there, then turn to the goal". If none is clear: grid A* (0.1 m, 8-connected, no corner cutting), smoothed, followed as a waypoint chain. Candidates are checked against static robots, moving robots (constant velocity, growing uncertainty) and teammates' planned trajectories, over time. Cost = time + clearance penalty + switching penalty. If nothing is clear: the candidate that collides latest, else brake. |
| Tracking | Command = reference velocity (a little ahead) + gain × position error. Latency is compensated by planning from where the robot will be when the command lands. While the robot follows its trajectory it keeps it; it replans on a new goal, lost tracking, or a blocked path. |
| Vision | Kalman filter per robot (constant velocity), grSim capture time mapped to the local clock, teleports detected, robots dropped after 0.5 s unseen. |
| Team | `move_team` plans robots in priority order; each one avoids the trajectories of the robots ahead of it. Periodic replanning is shared out with a CPU budget so the loop stays at 100 Hz. |
| Safety | Commands are only ever sent to a loopback address (`127.0.0.1`/`::1`); anything else raises `ValueError`. Importing the package opens no sockets. |

## API

`Session(backend, team="blue", rate_hz=100)`: the control loop for one team.
- `place(ours, theirs=None, ball=None)`: teleport robots (`{id: Pose}`); robots not listed are removed. Waits until vision sees everyone at rest, else raises with the missing ids.
- `run(controllers, goals, timeout=..., on_cycle=..., until=...)`: the general loop the moves below are built on.

Moves (each returns a `RunLog`; `summarize(log)` gives the metrics):

| Function | Does |
|---|---|
| `move_to(s, id, pose, avoid=True)` | drive to a pose (avoiding everything when `avoid`) |
| `rotate_to(s, id, theta)` | turn on the spot |
| `hold_pose(s, id, pose, seconds)` | actively hold a pose |
| `follow_waypoints(s, id, poses, through_speed=1.5)` | pass waypoints at speed (scaled by the cosine of each turn; a right angle or sharper is a stop); returns one log per leg |
| `move_team(s, {id: pose}, priority=None)` | several robots at once, coordinated |
| `drive_opponents(team, {id: (vx, vy)})` | an `on_cycle` hook that drives scripted obstacles |

Tuning lives in `ControlConfig` (limits, gains, latency, tolerances),
`PlannerConfig` (clearance, horizon, candidates) and `Limits` (`vmax` 3.0 m/s,
`acc`/`brk` 3.4 m/s², calibrated against grSim; these are simulator values, not
measurements of AIM's robots).

`ResultWriter(root, scenario)` writes `trials.csv`, `summary.json`, a trace CSV
per run (`t, id, x, y, theta, vx, vy, ref_*, cmd_*, track_err, clearance,
plan_kind, plan_ms, replanned`) and plots.

Module map: `trajectory` · `planner` · `controller` · `tracking` · `session` ·
`moves` · `metrics` · `grsim` (UDP link) · `offline` (stand-in sim) · `wire`
(protobuf) · `cli` (shared scenario options).

## Scenarios (in `zain/`)

Each follows the repo's standard (Purpose, Parameters, Setup, Actions,
Results in the docstring); `-h` lists options. Common options: `--offline`,
`--vision-port`, `--control-port`, `--team`, `--trials`, `--seed`, `--vmax`,
`--acc`, `--out`, `--no-plot`. Results go to `zain/results/motion/<scenario>/<time>/`.

| Script | Shows |
|---|---|
| `move_to_point.py` | one point-to-point move with a heading change, back and forth |
| `max_speed_run.py` | 8 m sprint: time vs the time-optimal bound, top speed, braking, overshoot |
| `waypoint_course.py --course slalom\|square\|star` | waypoints passed at speed |
| `six_robot_swap.py` | six robots swap through the centre at once |
| `obstacle_avoidance.py --layout wall\|u_trap\|slalom\|crossing\|random\|all` | static and moving obstacles |

```bash
python zain/obstacle_avoidance.py --layout all --trials 3          # grSim, default ports
python zain/six_robot_swap.py --offline                             # no grSim
python zain/max_speed_run.py --vision-port 10020 --control-port 10300
```

grSim must show at least 11 robots per team (its Division B default) for the
obstacle layouts. On macOS run grSim headless (`grSim -H`), otherwise App Nap
throttles it when the window is hidden.

## Results

### grSim (real grSim 2.x, headless, on one Mac; 5 December 2026)

| Scenario | Trials | Result |
|---|---|---|
| `move_to_point` (7.3 m + 90° turn) | 4/4 | 3.43 s (worst 3.44), final error 13.7 mm / 0.02°, tracking RMS 36 mm, no overshoot, top speed 3.05 m/s |
| `max_speed_run` (8 m) | 4/4 | 3.88–3.92 s vs 3.55 s time-optimal (90.5–91.4 %), top speed 3.02–3.04 m/s, no overshoot |
| `waypoint_course` slalom (7 wp) | 3/3 | 12.25–12.38 s, tracking RMS 20–21 mm |
| `waypoint_course` square (4 wp) | 3/3 | 7.90–7.98 s, tracking RMS 22–23 mm |
| `waypoint_course` star (5 wp) | 3/3 | 11.52–11.58 s, tracking RMS 22–23 mm |
| `six_robot_swap` | 6/6 rounds | all six arrive in 3.00–3.31 s, 0 contacts, closest gap 0.065–0.14 m |
| `obstacle_avoidance` wall | 3/3 | 3.43–3.52 s, gap ≥ 0.12 m |
| `obstacle_avoidance` u_trap | 3/3 | 3.50–3.51 s, gap 0.02–0.04 m (A* path used) |
| `obstacle_avoidance` slalom | 3/3 | 3.45–3.57 s, gap ≥ 0.11 m |
| `obstacle_avoidance` crossing (2 robots at 1.5 m/s) | 3/3 | 3.50–3.77 s, gap ≥ 0.50 m |
| `obstacle_avoidance` random (10 robots) | 3/3 | 3.36–3.59 s, gap ≥ 0.10 m |

"Gap" is the closest edge-to-edge distance between robots (vision).
Success = arrived within 2 cm / 2° and slower than 0.15 m/s for 0.1 s,
without touching another robot.

### Offline stand-in (not grSim)

All scenarios also pass on `OfflineSim` (33/33 trials across the scenarios on
the final code; for example move_to_point with 10–11 mm final error). Use it to
check that a scenario runs, not as evidence about grSim behaviour.

### Unit tests

```bash
python -m pytest zain/tests -q        # 56 tests, ~2 s, no grSim needed
```

They cover:
- **Trajectories:** closed-form times, exact end states, speed limits, synchronisation over 3,000 random cases, continuity.
- **Wire format:** encoders and decoder against the official generated protobuf classes (skipped if `~/aim/grsim-pilot/proto` or `AIM_PROTO_DIR` is missing), and malformed packets.
- **Filter:** accuracy, heading wrap, teleports, lost robots.
- **Planner:** direct path, wall, U-trap via A*, crossing robot, teammate trajectory, field limits.
- **Closed loop:** offline runs of every move, results files.
- **Safety:** non-loopback hosts refused; import opens no sockets.

## Known limits

- **Planning time:** the planner is pure Python, about 0.2 ms when the path is clear and 11–20 ms when blocked on this Mac (30–55 ms peaks in grSim runs, sharing the CPU with grSim). The session budgets periodic replans so the loop stays at 100 Hz (median cycle 10.0 ms in the six-robot swap). Cycles where several robots must replan at once can take up to ~100 ms.
- **Final error in grSim:** about 13 mm, consistently, within the 2 cm tolerance. There is no integral term; one would remove this steady offset.
- **Pass-through speed:** a requested waypoint velocity that the geometry cannot reach with both axes arriving together is reduced (×0.5, ×0.25, then 0). The position is always exact.
- **Vision latency:** the filter cannot observe a constant vision delay without synchronised clocks. `ControlConfig.latency` (0.03 s) covers it.
- **Opponents:** they are predicted at constant velocity with growing uncertainty. There is no intent model.
- **Helpers:** `rotate_to`, `hold_pose` and `follow_waypoints` have the same names as the stubs in `helpers/helpers_behaviors.py`, so they can back those stubs. `helpers/` itself is not modified; wiring them in is up to whoever owns `helpers/`.
