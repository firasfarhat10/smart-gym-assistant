"""Tests de l'etape 3 : dessin, evaluation, interface."""
import csv
from pathlib import Path

import numpy as np
import pytest

import evaluate
from smart_gym.pipeline import Analysis
from smart_gym.pose_estimator import PoseFrame
from smart_gym.session import WorkoutSession
from smart_gym.visualizer import annotate, plain
from tests.test_step2 import play, skeleton

ROOT = Path(__file__).resolve().parents[1]


def row(name, exercise, reps, manual, auto, seen):
    return dict(video=name, exercise=exercise, view="front", reps=reps, pred_manual=manual, pred_auto=auto,
                recognized=seen, partial=0, mean_score=80, reliable_pct=90, fps=30, notes="")


ROWS = [row("a.mp4", "squat", 10, 10, 10, "squat"), row("b.mp4", "squat", 10, 8, 0, "push_up"),
        row("c.mp4", "bicep_curl", 5, 6, 6, "bicep_curl")]


def test_metrics_by_hand():
    m = evaluate.count_metrics(ROWS, "pred_manual")
    assert m == {"videos": 3, "mae": 1.0, "biais": -0.33, "exact_pct": 33.3, "a_1_pres_pct": 66.7,
                 "erreur_relative_pct": 12.0}


def test_confusion_matrix():
    names, matrix = evaluate.confusion(ROWS)
    squat, push = names.index("squat"), names.index("push_up")
    assert matrix.sum() == 3 and matrix[squat, squat] == 1 and matrix[squat, push] == 1


def test_annotations_without_reps_are_ignored(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("video,exercise,reps\ndev/a.mp4,squat,12\ndev/b.mp4,squat,\n", encoding="utf-8")
    assert {k: v["reps"] for k, v in evaluate.load_annotations(path).items()} == {"a.mp4": 12}


def test_project_annotations_are_complete():
    with open(ROOT / "data" / "annotations.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    people = {s: {r["subject"] for r in rows if r["split"] == s} for s in ("dev", "test")}
    assert not people["dev"] & people["test"]  # personne n'est dans les deux jeux


@pytest.mark.parametrize("size", [(480, 640), (1280, 720)])
def test_drawing_works_with_and_without_a_person(size):
    session, frame = WorkoutSession("squat"), np.zeros((*size, 3), np.uint8)
    play(session, "squat", n=2, lean=65)
    pose, _ = session.update(skeleton(99.0, "squat", 100))
    assert annotate(frame, pose, session).any() and not frame.any()  # l'original est intact
    annotate(frame, PoseFrame.empty(0.0), WorkoutSession())


def test_accents_are_removed_for_opencv():
    assert plain("Poussez les genoux vers l'extérieur") == "Poussez les genoux vers l'exterieur"


def test_interface_starts():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Webcam").run()
    assert not app.exception


def test_results_page(tmp_path):
    """Affiche une seance complete : detecte aussi une dependance incompatible."""
    testing = pytest.importorskip("streamlit.testing.v1")
    result = Analysis(WorkoutSession("bicep_curl"), frames=300, seconds=10.0)
    play(result.session, "bicep_curl", n=3)
    result.curve = [{"t": i / 30, "exercise": "bicep_curl", "left": 90.0, "right": float("nan")} for i in range(30)]
    app = testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.session_state["result"], app.session_state["folder"] = result, tmp_path
    app.run()
    assert not app.exception
    assert [m.value for m in app.metric][:2] == ["Curl biceps", "3"]
    assert len(app.dataframe[0].value) == 3


def test_mediapipe_is_imported_before_pandas_in_the_interface():
    """Ordre obligatoire sous Windows, voir le commentaire en tete de app.py."""
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert source.index("import mediapipe") < min(source.index("import pandas"), source.index("import streamlit"))
