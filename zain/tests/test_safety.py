"""Commands can only go to this machine, and importing the package does nothing on the network."""

import importlib
import socket

import pytest

from motion.grsim import GrSimConfig, GrSimLink


@pytest.mark.parametrize("host", ["192.168.1.20", "10.0.0.7", "8.8.8.8", "0.0.0.0", "224.5.23.2"])
def test_non_loopback_hosts_are_refused(host):
    with pytest.raises(ValueError, match="non-loopback"):
        GrSimLink(GrSimConfig(host=host))


def test_with_base_ports_keeps_grsim_convention():
    c = GrSimConfig.with_base_ports(10020, 10300)
    assert (c.vision_port, c.control_port, c.blue_port, c.yellow_port) == (10020, 10300, 10301, 10302)
    assert c.host == "127.0.0.1"


def test_import_opens_no_sockets(monkeypatch):
    opened = []
    real = socket.socket

    class Spy(real):
        def __init__(self, *a, **k):
            opened.append(a)
            super().__init__(*a, **k)

    monkeypatch.setattr(socket, "socket", Spy)
    import motion
    importlib.reload(motion)
    assert opened == []
