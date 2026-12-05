"""Vision filter: position/velocity accuracy, capture-time handling, teleports, lost robots."""

import math

import numpy as np
import pytest

from motion.trajectory import BangBang2D, Limits
from motion.tracking import World
from motion.wire import Detection, DetectionFrame

RATE, NOISE, DELAY = 60.0, 0.0015, 0.010


def feed(world, traj_fn, t_end, rng, clock_offset=1000.0, theta_fn=lambda t: 0.3):
    """Feed noisy detections of a known motion; return (true, estimated) samples."""
    out = []
    for k in range(int(t_end * RATE)):
        t = k / RATE
        p = traj_fn(t)
        det = Detection("blue", 1, p[0] + rng.normal(0, NOISE), p[1] + rng.normal(0, NOISE),
                        theta_fn(t) + rng.normal(0, 0.005))
        now = t + DELAY
        world.update([DetectionFrame(t + clock_offset, robots=[det])], now)   # capture clock is offset
        s = world.robot("blue", 1, now)
        out.append((t, now, s))
    return out


def test_constant_velocity_estimate():
    rng = np.random.default_rng(0)
    w = World()
    v = np.array([1.2, -0.7])
    samples = feed(w, lambda t: np.array([-2.0, 1.0]) + v * t, 3.0, rng)
    errs = [np.hypot(*(s.vel - v)) for t, now, s in samples if t > 0.5]
    # Measured ~0.10 m/s RMS with 1.5 mm noise at 60 Hz: the filter is tuned
    # for low lag on bang-bang motion (Q_POS = 2), not for smooth velocity.
    assert np.sqrt(np.mean(np.square(errs))) < 0.13
    assert np.hypot(*(np.mean([s.vel for t, now, s in samples if t > 0.5], axis=0) - v)) < 0.02   # unbiased
    # Capture times are mapped to the local clock assuming the fastest frame had
    # zero transport delay (a constant delay cannot be observed without synced
    # clocks). With a constant delay, the state "at now" is therefore the truth
    # at capture time; ControlConfig.latency covers the rest.
    pos_err = [np.hypot(*(s.pos - (np.array([-2.0, 1.0]) + v * t))) for t, now, s in samples if t > 0.5]
    assert np.mean(pos_err) < 0.004


def test_bang_bang_motion_velocity_error():
    rng = np.random.default_rng(1)
    w = World()
    b = BangBang2D.generate((-3, -1), (0, 0), (3, 1), (0, 0), Limits())
    samples = feed(w, lambda t: b.pos(t), b.total_time + 0.5, rng)
    errs = [np.hypot(*(s.vel - b.vel(now))) for t, now, s in samples if t > 0.3]
    assert np.sqrt(np.mean(np.square(errs))) < 0.12


def test_heading_wraps_through_pi():
    rng = np.random.default_rng(2)
    w = World()
    samples = feed(w, lambda t: np.zeros(2), 2.0, rng, theta_fn=lambda t: math.remainder(2.5 + 2.0 * t, 2 * math.pi))
    t, now, s = samples[-1]
    assert abs(math.remainder(s.theta - (2.5 + 2.0 * now), 2 * math.pi)) < 0.03
    omegas = [s.omega for t, now, s in samples if t > 1.0]
    assert np.mean(omegas) == pytest.approx(2.0, abs=0.1)


def test_teleport_resets_the_track():
    w = World()
    for k in range(30):
        w.update([DetectionFrame(k / 60, robots=[Detection("blue", 0, 0.0, 0.0, 0.0)])], k / 60)
    w.update([DetectionFrame(0.5, robots=[Detection("blue", 0, 2.0, 2.0, 0.0)])], 0.5)
    s = w.robot("blue", 0, 0.5)
    assert np.allclose(s.pos, [2.0, 2.0]) and np.allclose(s.vel, 0.0)


def test_robot_is_lost_after_timeout_and_missing_heading_is_ignored():
    w = World()
    w.update([DetectionFrame(0.0, robots=[Detection("yellow", 3, 1.0, 1.0, math.nan)])], 0.0)
    s = w.robot("yellow", 3, 0.1)
    assert s is not None and s.theta == 0.0
    assert w.robot("yellow", 3, World.LOST_AFTER + 0.01) is None
    assert w.robot("blue", 3, 0.1) is None
