"""Annotations dessinees sur l'image : squelette, angles, compteur, conseils."""
from __future__ import annotations

import unicodedata

import cv2
import numpy as np

from .pose_estimator import LANDMARKS as L
from .pose_estimator import PoseFrame
from .session import WorkoutSession

BONES = [("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"),
         ("knee", "ankle"), ("ankle", "heel"), ("heel", "foot"), ("ankle", "foot")]
# Couleurs BGR (convention OpenCV)
BLUE, GRAY, WHITE, DARK = (224, 125, 37), (150, 150, 150), (255, 255, 255), (25, 25, 25)
GREEN, AMBER, RED = (35, 172, 10), (21, 179, 251), (61, 60, 220)


def plain(text: str) -> str:
    """Les polices d'OpenCV n'ont pas d'accents : on les retire (é -> e)."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def score_color(score: int | None) -> tuple[int, int, int]:
    if score is None:
        return GRAY
    return GREEN if score >= 80 else AMBER if score >= 50 else RED


def _text(img, text, org, scale, color, thick=1):
    cv2.putText(img, plain(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_skeleton(img: np.ndarray, pose: PoseFrame, scale: float) -> None:
    """Bleu : landmark fiable. Gris : cache, position devinee par le modele."""
    if not pose.detected:
        return
    reliable = pose.reliable if pose.reliable is not None else np.ones(33, bool)
    edges = [(L[f"{s}_{a}"], L[f"{s}_{b}"]) for s in ("left", "right") for a, b in BONES]
    edges += [(L["left_shoulder"], L["right_shoulder"]), (L["left_hip"], L["right_hip"])]
    pts = {i: tuple(np.round(pose.image[i]).astype(int).tolist())
           for e in edges for i in e if np.isfinite(pose.image[i]).all()}
    width = max(2, round(3 * scale))
    for a, b in edges:
        if a in pts and b in pts:
            ok = reliable[a] and reliable[b]
            cv2.line(img, pts[a], pts[b], BLUE if ok else GRAY, width if ok else 1, cv2.LINE_AA)
    for i, p in pts.items():
        cv2.circle(img, p, width + 1, WHITE if reliable[i] else GRAY, -1, cv2.LINE_AA)


def draw_angles(img: np.ndarray, pose: PoseFrame, session: WorkoutSession, scale: float) -> None:
    tracker = session.tracker
    if tracker is None or not pose.detected:
        return
    joint = tracker.config.joints[1]
    for side, value in tracker.angles.items():
        if not np.isfinite(value):
            continue
        # Un seul signal pour les deux cotes : on l'ecrit du cote le mieux vu.
        where = side if side != "both" else max(
            ("left", "right"), key=lambda s: pose.visibility[L[f"{s}_{joint}"]])
        point = pose.image[L[f"{where}_{joint}"]]
        if np.isfinite(point).all():
            x, y = np.round(point).astype(int)
            for color, thick in ((DARK, 4), (WHITE, 1)):  # contour sombre : lisible partout
                _text(img, f"{value:.0f} deg", (int(x) + 12, int(y)), 0.6 * scale, color, round(thick * scale) or 1)


def draw_panel(img: np.ndarray, session: WorkoutSession, scale: float) -> None:
    """Bandeau haut : exercice, reps, phase, score. Bandeau bas : conseils."""
    h, w = img.shape[:2]
    top = int(78 * scale)
    img[:top] = (img[:top] * 0.25).astype(np.uint8)
    tracker, last = session.tracker, session.records[-1] if session.records else None
    label = tracker.config.label if tracker else "Exercice : recherche..."
    _text(img, label, (int(12 * scale), int(28 * scale)), 0.75 * scale, WHITE, max(1, round(2 * scale)))
    _text(img, f"Reps {session.count()}", (int(12 * scale), int(64 * scale)), 1.0 * scale, WHITE, max(1, round(2 * scale)))
    if tracker and not tracker.config.bilateral:
        phase = {"extended": "tendu", "flexed": "flechi"}[tracker.counter.phase.value]
        _text(img, phase, (int(175 * scale), int(64 * scale)), 0.6 * scale, WHITE)
    if last and last.score is not None:
        text = f"{last.score}/100"
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0 * scale, max(1, round(2 * scale)))[0][0]
        _text(img, "Derniere rep", (w - size - int(12 * scale), int(24 * scale)), 0.5 * scale, WHITE)
        _text(img, text, (w - size - int(12 * scale), int(64 * scale)), 1.0 * scale,
              score_color(last.score), max(1, round(2 * scale)))
    messages = last.messages.split(" | ")[:2] if last and last.messages else []
    for i, message in enumerate(reversed(messages)):
        y = h - int((14 + 34 * i) * scale)
        cv2.rectangle(img, (0, y - int(24 * scale)), (w, y + int(10 * scale)), DARK, -1)
        _text(img, "! " + message, (int(12 * scale), y), 0.65 * scale, AMBER, max(1, round(1.5 * scale)))


def annotate(frame: np.ndarray, pose: PoseFrame, session: WorkoutSession) -> np.ndarray:
    img = frame.copy()
    scale = max(0.5, min(img.shape[:2]) / 600)
    draw_skeleton(img, pose, scale)
    draw_angles(img, pose, session, scale)
    draw_panel(img, session, scale)
    return img
