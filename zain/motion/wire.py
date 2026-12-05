"""Protobuf wire encoding for the few grSim messages we use.

Hand-written so the motion package needs no generated ``*_pb2.py`` files.
Field numbers follow the RoboCup SSL protocol files
(ssl_simulation_robot_control.proto, ssl_simulation_control.proto,
ssl_vision_wrapper.proto, ssl_vision_detection.proto, ssl_gc_common.proto).
``tests/test_wire.py`` checks every encoder and the decoder against the
official generated classes when they are available.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

# ssl_gc_common.proto: enum Team { UNKNOWN = 0; YELLOW = 1; BLUE = 2; }
TEAM_CODE = {"yellow": 1, "blue": 2}


# ------------------------------------------------------------------- encoding
class _Writer:
    __slots__ = ("buf",)

    def __init__(self) -> None:
        self.buf = bytearray()

    def _varint(self, v: int) -> None:
        while v >= 0x80:
            self.buf.append((v & 0x7F) | 0x80)
            v >>= 7
        self.buf.append(v)

    def _key(self, num: int, wire_type: int) -> None:
        self._varint(num << 3 | wire_type)

    def uint(self, num: int, v: int) -> "_Writer":
        self._key(num, 0)
        self._varint(int(v))
        return self

    def boolean(self, num: int, v: bool) -> "_Writer":
        return self.uint(num, 1 if v else 0)

    def f32(self, num: int, v: float) -> "_Writer":
        self._key(num, 5)
        self.buf += struct.pack("<f", float(v))
        return self

    def msg(self, num: int, sub: "_Writer") -> "_Writer":
        self._key(num, 2)
        self._varint(len(sub.buf))
        self.buf += sub.buf
        return self

    def bytes(self) -> bytes:
        return bytes(self.buf)


@dataclass
class RobotCommand:
    """One robot's velocity command (and optional kicker/dribbler).

    ``frame="global"``: (vx, vy) in field coordinates.
    ``frame="local"``:  (vx, vy) = (forward, left) in robot coordinates.
    ``w`` is the rotation rate in rad/s (counter-clockwise positive).
    """

    id: int
    vx: float = 0.0
    vy: float = 0.0
    w: float = 0.0
    frame: str = "global"
    kick_speed: float = 0.0
    dribbler: float = 0.0


def encode_robot_control(commands) -> bytes:
    """ssl_simulation_robot_control.RobotControl for one team."""
    top = _Writer()
    for c in commands:
        vel = _Writer().f32(1, c.vx).f32(2, c.vy).f32(3, c.w)
        # RobotMoveCommand: local_velocity = 2, global_velocity = 3
        move = _Writer().msg(2 if c.frame == "local" else 3, vel)
        rc = _Writer().uint(1, c.id).msg(2, move)
        if c.kick_speed > 0:
            rc.f32(3, c.kick_speed)
        # Always send the dribbler: grSim keeps the last value when it is omitted.
        rc.f32(5, c.dribbler)
        top.msg(1, rc)
    return top.bytes()


@dataclass
class Placement:
    """Where to teleport one robot. ``present=False`` removes it from the field."""

    id: int
    team: str = "blue"
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    present: bool = True


def encode_simulator_command(robots=(), ball=None) -> bytes:
    """ssl_simulation_control.SimulatorCommand with teleports.

    ``ball`` is ``(x, y)`` or ``(x, y, vx, vy)`` in metres / metres per second.
    """
    ctl = _Writer()
    if ball is not None:
        x, y, *v = ball
        vx, vy = (v + [0.0, 0.0])[:2]
        ctl.msg(1, _Writer().f32(1, x).f32(2, y).f32(3, 0.0).f32(4, vx).f32(5, vy).f32(6, 0.0))
    for r in robots:
        rid = _Writer().uint(1, r.id).uint(2, TEAM_CODE[r.team])
        tr = _Writer().msg(1, rid)
        if r.present:
            tr.f32(2, r.x).f32(3, r.y).f32(4, r.theta).f32(5, r.vx).f32(6, r.vy).f32(7, 0.0)
        tr.boolean(8, r.present)
        ctl.msg(2, tr)
    return _Writer().msg(1, ctl).bytes()


# ------------------------------------------------------------------- decoding
@dataclass
class Detection:
    """One robot seen by one camera (metres, radians; ``theta`` is NaN when vision gave none)."""

    team: str
    id: int
    x: float
    y: float
    theta: float
    confidence: float = 1.0


@dataclass
class DetectionFrame:
    """One camera frame: robots and balls with grSim's capture time."""

    t_capture: float
    camera_id: int = 0
    frame_number: int = 0
    robots: list = field(default_factory=list)   # [Detection]
    balls: list = field(default_factory=list)    # [(x, y, confidence)]


class _Reader:
    __slots__ = ("data", "pos", "end")

    def __init__(self, data: bytes, pos: int = 0, end: int | None = None) -> None:
        self.data, self.pos = data, pos
        self.end = len(data) if end is None else end

    def more(self) -> bool:
        return self.pos < self.end

    def varint(self) -> int:
        shift = result = 0
        while True:
            if self.pos >= self.end or shift > 63:
                raise ValueError("truncated varint")
            b = self.data[self.pos]
            self.pos += 1
            result |= (b & 0x7F) << shift
            if not b & 0x80:
                return result
            shift += 7

    def key(self) -> tuple[int, int]:
        k = self.varint()
        return k >> 3, k & 7

    def f32(self) -> float:
        if self.pos + 4 > self.end:
            raise ValueError("truncated float")
        (v,) = struct.unpack_from("<f", self.data, self.pos)
        self.pos += 4
        return v

    def f64(self) -> float:
        if self.pos + 8 > self.end:
            raise ValueError("truncated double")
        (v,) = struct.unpack_from("<d", self.data, self.pos)
        self.pos += 8
        return v

    def sub(self) -> "_Reader":
        n = self.varint()
        if self.pos + n > self.end:
            raise ValueError("truncated message")
        r = _Reader(self.data, self.pos, self.pos + n)
        self.pos += n
        return r

    def skip(self, wire_type: int) -> None:
        if wire_type == 0:
            self.varint()
        elif wire_type == 1:
            self.pos += 8
        elif wire_type == 2:
            self.sub()
        elif wire_type == 5:
            self.pos += 4
        else:
            raise ValueError(f"unsupported wire type {wire_type}")


def _robot(r: _Reader, team: str) -> Detection:
    d = Detection(team, 0, 0.0, 0.0, math.nan)      # theta stays NaN if not reported
    while r.more():
        f, wt = r.key()
        if f == 1 and wt == 5:
            d.confidence = r.f32()
        elif f == 2 and wt == 0:
            d.id = r.varint()
        elif f == 3 and wt == 5:
            d.x = r.f32() / 1000.0
        elif f == 4 and wt == 5:
            d.y = r.f32() / 1000.0
        elif f == 5 and wt == 5:
            d.theta = r.f32()
        else:
            r.skip(wt)
    return d


def _ball(r: _Reader) -> tuple[float, float, float]:
    x = y = 0.0
    conf = 1.0
    while r.more():
        f, wt = r.key()
        if f == 1 and wt == 5:
            conf = r.f32()
        elif f == 3 and wt == 5:
            x = r.f32() / 1000.0
        elif f == 4 and wt == 5:
            y = r.f32() / 1000.0
        else:
            r.skip(wt)
    return x, y, conf


def decode_wrapper(data: bytes) -> DetectionFrame | None:
    """Decode an SSL_WrapperPacket. Returns None for geometry-only or malformed packets."""
    try:
        top = _Reader(data)
        frame = None
        while top.more():
            f, wt = top.key()
            if f != 1 or wt != 2:          # 1 = detection; geometry (2) is ignored
                top.skip(wt)
                continue
            d = top.sub()
            frame = DetectionFrame(0.0)
            while d.more():
                g, w2 = d.key()
                if g == 1 and w2 == 0:
                    frame.frame_number = d.varint()
                elif g == 2 and w2 == 1:
                    frame.t_capture = d.f64()
                elif g == 4 and w2 == 0:
                    frame.camera_id = d.varint()
                elif g == 5 and w2 == 2:
                    frame.balls.append(_ball(d.sub()))
                elif g == 6 and w2 == 2:
                    frame.robots.append(_robot(d.sub(), "yellow"))
                elif g == 7 and w2 == 2:
                    frame.robots.append(_robot(d.sub(), "blue"))
                else:
                    d.skip(w2)
        return frame
    except (ValueError, IndexError, struct.error):
        return None
