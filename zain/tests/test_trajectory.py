"""Bang-bang trajectories: exact end states, limits, synchronisation, closed forms."""

import math

import numpy as np
import pytest

from motion.trajectory import BangBang1D, BangBang2D, Limits, OrientTrajectory, Path2D, wrap_angle

L = Limits()


def rest_to_rest_time(d: float, vmax: float, acc: float) -> float:
    """Closed form for a symmetric rest-to-rest move."""
    if d <= vmax * vmax / acc:                       # triangular
        return 2.0 * math.sqrt(d / acc)
    return d / vmax + vmax / acc                     # trapezoidal


@pytest.mark.parametrize("d", [0.05, 0.5, 2.0, 2.65, 4.0, 9.0])
def test_1d_rest_to_rest_matches_closed_form(d):
    p = BangBang1D.generate(0.0, 0.0, d, 0.0, 3.0, 3.4, 3.4)
    assert p.total_time == pytest.approx(rest_to_rest_time(d, 3.0, 3.4), abs=1e-9)


def test_1d_random_profiles_end_exactly_and_respect_limits():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        s0, s1 = rng.uniform(-5, 5, 2)
        vmax, acc, brk = rng.uniform(0.3, 3.5), rng.uniform(0.5, 5), rng.uniform(0.5, 5)
        v0, v1 = rng.uniform(-1.5, 1.5, 2) * vmax
        p = BangBang1D.generate(s0, v0, s1, v1, vmax, acc, brk)
        T = p.total_time
        s, v, _ = p.at(T)
        assert s == pytest.approx(s1, abs=1e-6)
        assert v == pytest.approx(np.clip(v1, -vmax, vmax), abs=1e-6)
        ts = np.linspace(0, T, 300)
        _, vs = p.sample(ts)
        # Never faster than vmax, unless it starts faster and is braking down.
        assert np.all(np.abs(vs) <= max(vmax, abs(v0)) + 1e-6)
        assert BangBang1D.duration(s0, v0, s1, v1, vmax, acc, brk) == pytest.approx(T, abs=1e-9)


def test_1d_is_continuous():
    p = BangBang1D.generate(0.0, 1.0, -2.0, 0.5, 3.0, 3.4, 2.0)
    ts = np.linspace(-0.1, p.total_time + 0.1, 5000)
    s, v = p.sample(ts)
    assert np.max(np.abs(np.diff(s))) < 3.0 * (ts[1] - ts[0]) * 1.01 + 1e-9
    assert np.max(np.abs(np.diff(v))) < 3.4 * (ts[1] - ts[0]) * 1.01 + 1e-9


def test_2d_rest_to_rest_along_an_axis_is_1d_optimal():
    b = BangBang2D.generate((0, 0), (0, 0), (4.0, 0.0), (0, 0), L)
    assert b.total_time == pytest.approx(rest_to_rest_time(4.0, 3.0, 3.4), abs=2e-3)


@pytest.mark.parametrize("final_velocity", [False, True])
def test_2d_random_profiles_are_synchronised_and_end_on_target(final_velocity):
    rng = np.random.default_rng(7)
    for _ in range(1500):
        p0, p1 = rng.uniform(-4, 4, 2), rng.uniform(-4, 4, 2)
        v0 = rng.uniform(-2, 2, 2)
        v1 = rng.uniform(-2, 2, 2) if final_velocity else np.zeros(2)
        b = BangBang2D.generate(p0, v0, p1, v1, L)
        assert abs(b.x.total_time - b.y.total_time) < BangBang2D.SYNC_ACCURACY
        p, _ = b.at(b.total_time)
        # Axes may finish up to SYNC_ACCURACY apart: a few mm at most.
        assert np.hypot(*(p - p1)) < 3.5e-3
        if not final_velocity:
            assert np.all(b.final_pos == p1)


def test_2d_rest_to_rest_never_exceeds_vmax():
    rng = np.random.default_rng(3)
    for _ in range(500):
        p0, p1 = rng.uniform(-4, 4, 2), rng.uniform(-4, 4, 2)
        b = BangBang2D.generate(p0, (0, 0), p1, (0, 0), L)
        _, v = b.sample(np.linspace(0, b.total_time, 200))
        assert np.hypot(v[:, 0], v[:, 1]).max() <= L.vmax + 1e-6


def test_path2d_then_is_continuous_and_reaches_goal():
    first = BangBang2D.generate((0, 0), (0, 0), (2.0, 1.0), (0, 0), L)
    path = Path2D(first).then(0.4, np.array([3.0, -1.0]), np.zeros(2), L)
    t_cut = 0.4
    p_a, v_a = first.at(t_cut)
    p_b, v_b = path.at(t_cut + 1e-9)
    assert np.allclose(p_a, p_b, atol=1e-6) and np.allclose(v_a, v_b, atol=1e-6)
    assert np.allclose(path.pos(path.total_time), [3.0, -1.0], atol=3e-3)
    assert np.allclose(path.final_pos, [3.0, -1.0])


@pytest.mark.parametrize("theta0,theta1", [(0.0, math.pi / 2), (3.0, -3.0), (-3.0, 3.0), (0.0, math.pi)])
def test_orientation_takes_the_short_way(theta0, theta1):
    o = OrientTrajectory(theta0, 0.0, theta1, L.wmax, L.alpha)
    th, w = o.at(o.total_time + 0.1)
    assert abs(wrap_angle(th - theta1)) < 1e-6 and abs(w) < 1e-9
    turn = abs(wrap_angle(theta1 - theta0))
    assert abs(th - theta0) == pytest.approx(turn, abs=1e-6)


def test_limits_scaled():
    s = L.scaled(speed=0.5, accel=2.0)
    assert (s.vmax, s.acc, s.brk) == (1.5, 6.8, 6.8)
