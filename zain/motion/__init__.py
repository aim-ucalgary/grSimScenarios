"""AIM motion package: time-optimal movement and obstacle avoidance for grSim.

Quick start (grSim running on this machine, default ports)::

    from motion import GrSimLink, Session, Pose, move_to, summarize

    with Session(GrSimLink()) as s:
        s.place({0: Pose(-3.0, 0.0)})
        log = move_to(s, 0, Pose(3.0, 0.0, 1.57))
        print(summarize(log))

No grSim? Use ``OfflineSim()`` instead of ``GrSimLink()``.

Modules:
    trajectory  bang-bang trajectories (1D, synchronised 2D, heading)
    planner     hybrid A* + trajectory-sampling obstacle planner
    controller  trajectory tracking with latency compensation
    tracking    vision -> filtered robot/ball states (Kalman, capture-time stamped)
    session     the control loop (vision, controllers, commands, logging)
    moves       move_to, follow_waypoints, rotate_to, hold_pose, move_team
    metrics     run metrics, CSV/JSON results and plots
    grsim       UDP link to a local grSim (loopback only)
    offline     a small stand-in simulator for laptops without grSim
    wire        protobuf encoding of the grSim messages (no generated code needed)

Importing this package opens no sockets and sends nothing.
"""

from .controller import ControlConfig, MotionController, Pose, Tolerance
from .grsim import GrSimConfig, GrSimLink
from .metrics import ResultWriter, RunLog, summarize
from .moves import follow_waypoints, hold_pose, move_team, move_to, rotate_to
from .offline import OfflineConfig, OfflineSim
from .planner import Field, HybridPlanner, Obstacle, PlannerConfig
from .session import Session, drive_opponents
from .trajectory import BangBang1D, BangBang2D, Limits, OrientTrajectory, Path2D

__all__ = [
    "BangBang1D", "BangBang2D", "ControlConfig", "Field", "GrSimConfig", "GrSimLink", "HybridPlanner",
    "Limits", "MotionController", "Obstacle", "OfflineConfig", "OfflineSim", "OrientTrajectory", "Path2D",
    "PlannerConfig", "Pose", "ResultWriter", "RunLog", "Session", "Tolerance", "drive_opponents",
    "follow_waypoints", "hold_pose", "move_team", "move_to", "rotate_to", "summarize",
]
