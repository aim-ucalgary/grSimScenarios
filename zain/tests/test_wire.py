"""Hand-written protobuf encoding/decoding checked against the official generated classes.

The generated classes live outside this repo (``AIM_PROTO_DIR``, default
``~/aim/grsim-pilot/proto``); the cross-checks are skipped when they are missing.
"""

import math
import os
import sys
from pathlib import Path

import pytest

from motion.wire import (DetectionFrame, Placement, RobotCommand, decode_wrapper, encode_robot_control,
                         encode_simulator_command)

PROTO_DIR = Path(os.environ.get("AIM_PROTO_DIR", Path.home() / "aim/grsim-pilot/proto"))


def _pb2(name):
    if not PROTO_DIR.is_dir():
        pytest.skip(f"generated protobuf classes not found in {PROTO_DIR}")
    pytest.importorskip("google.protobuf")
    if str(PROTO_DIR) not in sys.path:
        sys.path.insert(0, str(PROTO_DIR))
    return __import__(name)


def test_robot_control_parses_with_official_classes():
    rc_pb2 = _pb2("ssl_simulation_robot_control_pb2")
    data = encode_robot_control([RobotCommand(3, 1.25, -0.5, 2.0, kick_speed=4.0, dribbler=100.0),
                                 RobotCommand(7, 0.3, 0.1, -1.0, frame="local")])
    msg = rc_pb2.RobotControl.FromString(data)
    a, b = msg.robot_commands
    assert a.id == 3
    assert a.move_command.WhichOneof("command") == "global_velocity"
    g = a.move_command.global_velocity
    assert (g.x, g.y, g.angular) == pytest.approx((1.25, -0.5, 2.0))
    assert a.kick_speed == pytest.approx(4.0) and a.dribbler_speed == pytest.approx(100.0)
    assert b.move_command.WhichOneof("command") == "local_velocity"
    lv = b.move_command.local_velocity
    assert (lv.forward, lv.left, lv.angular) == pytest.approx((0.3, 0.1, -1.0))
    assert not b.HasField("kick_speed")


def test_teleport_parses_with_official_classes():
    sc_pb2 = _pb2("ssl_simulation_control_pb2")
    data = encode_simulator_command([Placement(2, "yellow", 1.5, -2.0, 0.7), Placement(5, "blue", present=False)],
                                    ball=(0.1, 0.2, 1.0, -1.0))
    ctl = sc_pb2.SimulatorCommand.FromString(data).control
    ball = ctl.teleport_ball
    assert (ball.x, ball.y, ball.vx, ball.vy) == pytest.approx((0.1, 0.2, 1.0, -1.0))
    y, b = ctl.teleport_robot
    assert y.id.id == 2 and y.id.team == 1                    # YELLOW
    assert (y.x, y.y, y.orientation) == pytest.approx((1.5, -2.0, 0.7))
    assert y.present is True
    assert b.id.id == 5 and b.id.team == 2 and b.present is False


def _wrapper(frame_bytes: bytes) -> bytes:
    """SSL_WrapperPacket { detection = 1 } built by hand (its generated class is not available)."""
    n, out = len(frame_bytes), bytearray(b"\x0a")
    while True:
        out.append((n & 0x7F) | (0x80 if n > 0x7F else 0))
        n >>= 7
        if not n:
            break
    return bytes(out) + frame_bytes


def test_detection_frame_from_official_classes_decodes():
    det_pb2 = _pb2("ssl_vision_detection_pb2")
    f = det_pb2.SSL_DetectionFrame(frame_number=42, t_capture=1234.5678, t_sent=1234.57, camera_id=1)
    f.balls.add(confidence=0.9, x=100.0, y=-250.0, pixel_x=0, pixel_y=0)
    f.robots_blue.add(confidence=1.0, robot_id=4, x=-1500.0, y=750.0, orientation=1.0, pixel_x=0, pixel_y=0)
    f.robots_yellow.add(confidence=0.8, robot_id=9, x=10.0, y=20.0, orientation=-3.0, pixel_x=0, pixel_y=0)
    out = decode_wrapper(_wrapper(f.SerializeToString()))
    assert isinstance(out, DetectionFrame)
    assert out.frame_number == 42 and out.camera_id == 1
    assert out.t_capture == pytest.approx(1234.5678, abs=1e-9)          # double, not float
    by_team = {d.team: d for d in out.robots}
    assert by_team["blue"].id == 4
    assert (by_team["blue"].x, by_team["blue"].y) == pytest.approx((-1.5, 0.75))
    assert by_team["blue"].theta == pytest.approx(1.0, abs=1e-6)
    assert by_team["yellow"].id == 9 and by_team["yellow"].confidence == pytest.approx(0.8)
    (bx, by, bc), = out.balls
    assert (bx, by, bc) == pytest.approx((0.1, -0.25, 0.9))


@pytest.mark.parametrize("junk", [b"", b"\x0a", b"\x0a\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff", b"\x12\x00",
                                  bytes(range(256))])
def test_malformed_packets_return_none_not_raise(junk):
    out = decode_wrapper(junk)
    assert out is None or isinstance(out, DetectionFrame)


def test_geometry_only_packet_is_ignored():
    assert decode_wrapper(b"\x12\x00") is None        # wrapper field 2 (geometry), empty


def test_robot_orientation_missing_defaults_to_nan_or_zero():
    det_pb2 = _pb2("ssl_vision_detection_pb2")
    f = det_pb2.SSL_DetectionFrame(frame_number=1, t_capture=1.0, t_sent=1.0, camera_id=0)
    f.robots_blue.add(confidence=1.0, robot_id=0, x=0.0, y=0.0, pixel_x=0, pixel_y=0)
    out = decode_wrapper(_wrapper(f.SerializeToString()))
    th = out.robots[0].theta
    assert th == 0.0 or math.isnan(th)
