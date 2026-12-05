"""UDP link to a grSim running on THIS machine.

Every backend (this one and :class:`motion.offline.OfflineSim`) offers the same
small interface, so scenarios run unchanged on either:

    name                         "grsim" or "offline"
    now() -> float               seconds on the backend's clock
    sleep_until(t)               wait until now() >= t
    poll() -> [DetectionFrame]   vision frames received since the last poll
    send(team, [RobotCommand])   velocity commands for one team
    teleport([Placement], ball)  place robots / ball (simulator control)
    close()

Safety: commands are only ever sent to a loopback address, so a scenario can
never drive a robot on the network by mistake.
"""

from __future__ import annotations

import ipaddress
import socket
import struct
import time
from dataclasses import dataclass

from .wire import DetectionFrame, Placement, RobotCommand, decode_wrapper, encode_robot_control, \
    encode_simulator_command


@dataclass(frozen=True)
class GrSimConfig:
    """grSim network settings (grSim defaults; see its Communication panel)."""

    host: str = "127.0.0.1"
    vision_group: str = "224.5.23.2"
    vision_port: int = 10020
    control_port: int = 10300          # simulation control (teleports)
    blue_port: int = 10301
    yellow_port: int = 10302

    @classmethod
    def with_base_ports(cls, vision_port: int, control_port: int, host: str = "127.0.0.1") -> "GrSimConfig":
        """grSim's convention: blue = control + 1, yellow = control + 2."""
        return cls(host=host, vision_port=vision_port, control_port=control_port,
                   blue_port=control_port + 1, yellow_port=control_port + 2)


class GrSimLink:
    """Vision receiver and command sender for one grSim instance."""

    name = "grsim"

    def __init__(self, config: GrSimConfig = GrSimConfig()) -> None:
        if not ipaddress.ip_address(config.host).is_loopback:
            raise ValueError(f"refusing to send commands to non-loopback host {config.host!r}")
        self.config = config
        self._tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        self._rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            self._rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        self._rx.bind(("", config.vision_port))
        group = socket.inet_aton(config.vision_group)
        try:
            self._rx.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                                struct.pack("4s4s", group, socket.inet_aton("0.0.0.0")))
        except OSError:   # no default multicast route: join on loopback instead
            self._rx.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                                struct.pack("4s4s", group, socket.inet_aton("127.0.0.1")))
        self._rx.setblocking(False)
        self._ports = {"blue": config.blue_port, "yellow": config.yellow_port}

    # -- clock -------------------------------------------------------------
    @staticmethod
    def now() -> float:
        return time.monotonic()

    @staticmethod
    def sleep_until(t: float) -> None:
        delay = t - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    # -- vision ------------------------------------------------------------
    def poll(self) -> list[DetectionFrame]:
        frames = []
        while True:
            try:
                data = self._rx.recv(65535)
            except BlockingIOError:
                return frames
            frame = decode_wrapper(data)
            if frame is not None:
                frames.append(frame)

    # -- commands ----------------------------------------------------------
    def send(self, team: str, commands: list[RobotCommand]) -> None:
        self._tx.sendto(encode_robot_control(commands), (self.config.host, self._ports[team]))

    def teleport(self, robots: list[Placement] = (), ball=None) -> None:
        packet = encode_simulator_command(robots, ball)
        for _ in range(3):   # UDP: repeat so one lost packet cannot leave the scene half-placed
            self._tx.sendto(packet, (self.config.host, self.config.control_port))
            time.sleep(0.02)

    def close(self) -> None:
        self._tx.close()
        self._rx.close()

    def __enter__(self) -> "GrSimLink":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
