"""Tests de l'etape 2 avec un squelette simule : python -m pytest"""
import csv
import json

import numpy as np
import pytest

from smart_gym.angles import frame_features
from smart_gym.exercise_config import load_exercise
from smart_gym.exercise_recognizer import UNKNOWN, recognize
from smart_gym.form_feedback import evaluate_form
from smart_gym.pose_estimator import LANDMARKS, PoseFrame
from smart_gym.rep_counter import RepEvent
from smart_gym.session import WorkoutSession


def direction(deg):
    """Vecteur unitaire dans le plan x-y ; 0 = vers le haut, 90 = vers x positif."""
    r = np.radians(deg)
    return np.array([np.sin(r), -np.cos(r), 0.0])


def skeleton(t, exercise, angle, lean=20.0, hip_drop=0.0, knee_width=0.2, front=False):
    """Pose simulee de profil. angle : genou (squat) ou coude (pompe, curl)."""
    if exercise == "push_up":
        shoulder, ankle = np.array([0.0, 0.0, 0.0]), np.array([1.4, 0.0, 0.0])
        hip, knee = np.array([0.5, hip_drop, 0.0]), np.array([0.95, 0.0, 0.0])
        upper = 180.0
    else:
        bend = (180 - angle) / 2 if exercise == "squat" else 0.0
        torso = lean * bend / 45 if exercise == "squat" else 0.0
        hip = np.zeros(3)
        knee = hip - 0.4 * direction(-bend)
        ankle = knee - 0.4 * direction(bend)
        shoulder = hip + 0.5 * direction(torso)
        upper = 180.0
    elbow = shoulder + 0.3 * direction(upper)
    bend_arm = 0.0 if exercise == "squat" else 180 - angle
    wrist = elbow + 0.25 * direction(upper - bend_arm)
    nose = shoulder + (0.2 * direction(0) if exercise != "push_up" else np.array([-0.2, 0, 0]))
    world = np.zeros((33, 3))
    parts = dict(shoulder=shoulder, elbow=elbow, wrist=wrist, hip=hip, knee=knee, ankle=ankle)
    for sign, side in ((1, "left"), (-1, "right")):
        for name, p in parts.items():
            half = knee_width / 2 if name == "knee" else 0.1
            offset = np.array([half, 0, 0]) if front else np.array([0, 0, half])
            world[LANDMARKS[f"{side}_{name}"]] = p + sign * offset
    world[LANDMARKS["nose"]] = nose
    return PoseFrame(t, world[:, :2] * 400 + 500, world, np.ones(33))


def play(session, exercise, n=5, low=70, high=175, period=2.0, t0=0.0, slow=None, **kw):
    """Joue n reps. slow : periodes par rep, pour simuler la fatigue."""
    t = t0
    for i in range(n):
        p = slow[i] if slow else period
        for k in range(int(p * 30)):
            a = (low + high) / 2 + (high - low) / 2 * np.cos(2 * np.pi * k / (p * 30))
            session.update(skeleton(t, exercise, a, **kw))
            t += 1 / 30
    for _ in range(15):
        session.update(skeleton(t, exercise, high, **kw))
        t += 1 / 30
    session.finish()
    return t


@pytest.mark.parametrize("exercise", ["squat", "push_up", "bicep_curl"])
def test_auto_mode_recognizes_and_counts(exercise):
    s = WorkoutSession()
    play(s, exercise)
    assert (s.main_exercise, s.count(exercise)) == (exercise, 5)
    assert all(r.exercise == exercise for r in s.records)
    assert s.records[0].view == "side"


def test_auto_mode_follows_a_change_of_exercise():
    s = WorkoutSession()
    t = play(s, "squat", n=3)
    play(s, "bicep_curl", n=4, t0=t)
    assert (s.count("squat"), s.count("bicep_curl"), s.count("push_up")) == (3, 4, 0)


def test_manual_mode_counts_only_chosen_exercise():
    s = WorkoutSession("squat")
    play(s, "bicep_curl")
    assert s.records == []


def test_still_person_and_overhead_press_are_unknown():
    still = [frame_features(skeleton(i / 30, "squat", 178)) for i in range(60)]
    assert recognize(still) == UNKNOWN
    curl = [frame_features(skeleton(i / 30, "bicep_curl", 175 - 1.5 * i)) for i in range(60)]
    assert recognize(curl) == "bicep_curl"
    for row in curl:
        row["wrist_above_nose"] = 0.2  # mains au-dessus de la tete
    assert recognize(curl) == UNKNOWN
    assert recognize([]) == UNKNOWN


def test_legs_out_of_frame_are_not_a_squat():
    rows = [frame_features(skeleton(i / 30, "squat", 175 - 1.5 * i)) for i in range(60)]
    assert recognize(rows) == "squat"
    for row in rows:
        row["knee_both"] = float("nan")  # genoux caches : angle seulement devine
    assert recognize(rows) != "squat"


def messages(session):
    return " ".join(r.messages for r in session.records)


def test_good_squat_scores_higher_than_leaning_squat():
    good, bad = WorkoutSession("squat"), WorkoutSession("squat")
    play(good, "squat", lean=20)
    play(bad, "squat", lean=65)
    assert "buste" not in messages(good) and "buste" in messages(bad)
    assert good.summary()["exercises"]["squat"]["mean_score"] > bad.summary()["exercises"]["squat"]["mean_score"]


@pytest.mark.parametrize("drop,expected", [(0.0, ""), (0.25, "Remontez les hanches"), (-0.35, "Baissez les hanches")])
def test_push_up_hips(drop, expected):
    s = WorkoutSession("push_up")
    play(s, "push_up", hip_drop=drop)
    assert s.count() == 5
    assert (expected in messages(s)) if expected else ("hanches" not in messages(s))


def test_knees_are_judged_from_front_only():
    rep, rules = RepEvent(0, 1, 2, 80, 175), load_exercise("squat").form
    def report(front):
        rows = [frame_features(skeleton(i / 30, "squat", 90, knee_width=0.08, front=front)) for i in range(60)]
        return evaluate_form(rep, rows, rules)
    front, side = report(True), report(False)
    assert front.view == "front" and any("genoux" in m for m in front.messages) and "dos" in front.not_evaluated
    assert side.view == "side" and "genoux" in side.not_evaluated


def test_partial_reps_are_logged_without_score():
    s = WorkoutSession("squat")
    t = play(s, "squat", n=4, low=60)
    play(s, "squat", n=1, low=141, t0=t)
    assert s.count() == 4 and len(s.records) == 5
    assert s.records[-1].score is None and not s.records[-1].complete


def test_one_odd_rep_does_not_change_the_exercise():
    s = WorkoutSession()
    t = play(s, "squat", n=3)
    t = play(s, "bicep_curl", n=1, t0=t)
    play(s, "squat", n=3, t0=t)
    assert s.main_exercise == "squat" and s.count("squat") == 6 and s.count("bicep_curl") == 0


def test_fatigue_is_detected_only_when_reps_slow_down():
    tired, fresh = WorkoutSession("squat"), WorkoutSession("squat")
    play(tired, "squat", n=6, slow=[2, 2, 2, 2, 3, 3.5])
    play(fresh, "squat", n=6)
    assert tired.summary()["exercises"]["squat"]["fatigue_from_rep"] == 5
    assert fresh.summary()["exercises"]["squat"]["fatigue_from_rep"] is None


def test_export(tmp_path):
    s = WorkoutSession()
    play(s, "bicep_curl", n=2)
    reps, summary = s.export(tmp_path / "out" / "demo.v1")
    rows = list(csv.DictReader(open(reps, encoding="utf-8")))
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert len(rows) == len(data["reps"]) == data["exercises"]["bicep_curl"]["reps"] == 2
    assert rows[0]["side"] == "both"


def test_video_without_anybody():
    s = WorkoutSession()
    for i in range(30):
        s.update(PoseFrame.empty(i / 30))
    assert s.main_exercise == UNKNOWN and s.summary()["frames_with_pose"] == 0
