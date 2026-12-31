"""Tests de l'etape 1. Aucun ne demande de video ni MediaPipe : python -m pytest"""
import math

import numpy as np
import pytest

from smart_gym.angles import angle_deg, body_yaw_deg, fused_angle, view_from_yaw
from smart_gym.exercise_config import available_exercises, load_exercise
from smart_gym.pose_estimator import LANDMARKS, PoseFrame
from smart_gym.rep_counter import BilateralRepCounter, Phase, RepConfig, RepCounter
from smart_gym.smoothing import LandmarkSmoother, OneEuroFilter

CFG = RepConfig(swing_deg=25)


def cycles(n, period=2.0, fps=30, low=80, high=175, noise=0.0, seed=0):
    """n flexions sinusoidales, avec 0,5 s d'extension avant et apres."""
    t = np.arange(0, n * period + 1.0, 1 / fps)
    phase = np.clip(t - 0.5, 0, n * period) * 2 * np.pi / period
    angle = (high + low) / 2 + (high - low) / 2 * np.cos(phase)
    return t, angle + np.random.default_rng(seed).normal(0, noise, len(t))


def run(counter, t, *signals):
    for row in zip(t, *signals):
        counter.update(*map(float, row))
    counter.finish()
    return counter


def make_pose(t=0.0, vis=1.0):
    rng = np.random.default_rng(1)
    return PoseFrame(t, rng.uniform(0, 500, (33, 2)), rng.uniform(-1, 1, (33, 3)), np.full(33, vis))


# --- angles ---
def test_known_angles():
    assert angle_deg([1, 0], [0, 0], [0, 1]) == pytest.approx(90)
    assert angle_deg([-1, 0, 0], [0, 0, 0], [1, 0, 0]) == pytest.approx(180)
    assert math.isnan(angle_deg([0, 0], [0, 0], [1, 1]))


def test_angle_does_not_depend_on_distance():
    a, b, c = np.random.default_rng(0).normal(size=(3, 3))
    assert angle_deg(a, b, c) == pytest.approx(angle_deg(a * 0.2 + 5, b * 0.2 + 5, c * 0.2 + 5))


def test_fused_angle_is_the_mean_and_survives_a_missing_side():
    pose, joints = make_pose(), ["hip", "knee", "ankle"]
    left, right = (angle_deg(*(pose.world[LANDMARKS[f"{s}_{j}"]] for j in joints)) for s in ("left", "right"))
    assert fused_angle(pose, joints) == pytest.approx((left + right) / 2)
    pose.world[LANDMARKS["right_knee"]] = np.nan
    assert fused_angle(pose, joints) == pytest.approx(left)


@pytest.mark.parametrize("right,view", [((-.2, 0, 0), "front"), ((0, 0, .2), "side"), ((-.2, 0, .2), "oblique")])
def test_view(right, view):
    pose = make_pose()
    pose.world[LANDMARKS["left_shoulder"]] = 0
    pose.world[LANDMARKS["right_shoulder"]] = right
    assert view_from_yaw(body_yaw_deg(pose)) == view


# --- lissage ---
def test_one_euro_reduces_noise_with_little_lag():
    t = np.arange(0, 6, 1 / 30)
    clean = 0.3 * np.sin(2 * np.pi * 0.5 * t)
    noisy = clean + np.random.default_rng(0).normal(0, 0.01, len(t))
    f = OneEuroFilter()
    out = np.array([f(np.array([x]), 1 / 30)[0] for x in noisy])
    assert np.abs(np.diff(out, 2)).mean() < 0.6 * np.abs(np.diff(noisy, 2)).mean()
    assert np.abs(out - clean).max() < 0.06


def test_low_visibility_hold_then_unreliable_then_recovery():
    s, k = LandmarkSmoother(max_hold_s=0.3), LANDMARKS["left_knee"]
    ref = s(make_pose(0.0)).world[k]
    hidden = make_pose(0.2)
    hidden.world[k], hidden.visibility[k] = 99.0, 0.1  # valeur aberrante, peu visible
    out = s(hidden)
    assert np.allclose(out.world[k], ref) and out.reliable[k]
    hidden.t = 0.6
    out = s(hidden)
    assert not out.reliable[k] and np.isnan(out.reliable_only().world[k]).all()
    assert s(make_pose(0.7)).reliable[k]


def test_smoother_accepts_empty_frames():
    s = LandmarkSmoother()
    assert not s(PoseFrame.empty(0.0)).detected
    assert s(make_pose(0.1)).detected


# --- comptage ---
@pytest.mark.parametrize("fps", [10, 25, 30, 60])
@pytest.mark.parametrize("n", [0, 1, 10])
def test_count_does_not_depend_on_fps(n, fps):
    assert run(RepCounter(CFG), *cycles(n, fps=fps)).count == n


def test_count_with_noise():
    assert run(RepCounter(CFG), *cycles(10, noise=5)).count == 10


def test_same_config_adapts_to_different_people():
    """Le seuil fixe echouait ici : jamais sous 110 deg, ou jamais au-dessus de 155."""
    for low, high in ((40, 120), (120, 175), (75, 160)):
        assert run(RepCounter(CFG), *cycles(6, low=low, high=high)).count == 6


def test_trembling_smaller_than_swing_is_ignored():
    t = np.arange(0, 10, 1 / 30)
    assert run(RepCounter(CFG), t, 130 + 10 * np.sin(2 * np.pi * 1.5 * t)).count == 0


def test_glitch_of_two_frames_is_not_a_rep():
    t, a = cycles(0)
    a[14:16] = 60
    assert run(RepCounter(CFG), t, a).count == 0


def test_small_rep_among_big_ones_is_partial():
    t, a = cycles(4, low=70, high=175)
    t2, b = cycles(1, low=143, high=175)
    c = run(RepCounter(CFG), np.concatenate([t, t2 + t[-1] + 1 / 30]), np.concatenate([a, b]))
    assert (c.count, c.partial_count) == (4, 1)


def test_short_loss_is_tolerated_long_loss_resets():
    t, a = cycles(1, period=4.0)
    short, long = a.copy(), a.copy()
    short[60:75] = np.nan
    long[40:100] = np.nan
    assert run(RepCounter(CFG), t, short).count == 1
    assert run(RepCounter(CFG), t, long).count == 0


def test_rep_measurements():
    c, events = RepCounter(CFG), []
    for t, a in zip(*cycles(1)):
        events += filter(None, [c.update(float(t), float(a))])
    events += filter(None, [c.finish()])
    assert len(events) == 1 and c.phase is Phase.EXTENDED
    assert events[0].angle_min == pytest.approx(80, abs=4)
    assert events[0].angle_max == pytest.approx(175, abs=2)
    assert events[0].t_peak == pytest.approx(1.5, abs=0.2)


def test_bilateral_barbell_and_alternating():
    t, a = cycles(5)
    assert run(BilateralRepCounter(CFG), t, a, np.roll(a, 3)).count == 5
    left, right = np.full(len(t), 175.0), np.full(len(t), 175.0)
    for i in range(5):  # une rep sur deux pour chaque bras
        m = (t >= .5 + 2 * i) & (t < 2.5 + 2 * i)
        (left if i % 2 else right)[m] = a[m]
    assert run(BilateralRepCounter(CFG), t, left, right).count == 5


def test_invalid_thresholds_and_yaml():
    with pytest.raises(ValueError):
        RepConfig(swing_deg=0)
    assert {"squat", "push_up", "bicep_curl"} <= set(available_exercises())
    for name in available_exercises():
        assert load_exercise(name).name == name
