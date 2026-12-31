"""Chargement des exercices decrits en YAML (idee reprise du repo d'origine).

Ajouter un exercice = ajouter un fichier YAML, sans toucher au code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .angles import fused_angle, joint_angle
from .pose_estimator import PoseFrame
from .rep_counter import BilateralRepCounter, RepConfig, RepCounter, RepEvent

EXERCISE_DIR = Path(__file__).parent / "exercises"


@dataclass(frozen=True)
class ExerciseConfig:
    name: str
    label: str
    joints: list[str]
    bilateral: bool
    rep: RepConfig
    space: str = "world"          # angle de comptage : "world" (3D) ou "image" (2D)
    concentric: str = "extension"  # phase d'effort : 'extension' (squat, pompes) ou 'flexion' (curl)
    form: list[dict] = field(default_factory=list)  # regles lues par form_feedback.py


def available_exercises() -> list[str]:
    return sorted(p.stem for p in EXERCISE_DIR.glob("*.yaml"))


def load_exercise(name: str) -> ExerciseConfig:
    if name not in available_exercises():
        raise ValueError(f"Exercice inconnu : {name}. Choix : {available_exercises()}")
    data = yaml.safe_load((EXERCISE_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return ExerciseConfig(data["name"], data["label"], data["joints"],
                          data["bilateral"], RepConfig(**data["rep"]),
                          data["space"], data["concentric"], data["form"])


class ExerciseTracker:
    """Relie une pose au bon compteur : pose -> angle(s) -> reps."""

    def __init__(self, config: ExerciseConfig):
        self.config = config
        self.counter = (BilateralRepCounter if config.bilateral else RepCounter)(config.rep)
        self.angles: dict[str, float] = {}  # derniers angles, pour l'affichage

    @property
    def count(self) -> int:
        return self.counter.count

    def update(self, pose: PoseFrame) -> list[RepEvent]:
        joints, space = self.config.joints, self.config.space
        if self.config.bilateral:
            pose = pose.reliable_only()  # un bras cache ne doit pas creer de reps
            self.angles = {s: joint_angle(pose, s, joints, space) for s in ("left", "right")}
            return self.counter.update(pose.t, self.angles["left"], self.angles["right"])
        self.angles = {"both": fused_angle(pose, joints, space)}
        event = self.counter.update(pose.t, self.angles["both"])
        return [event] if event else []

    def finish(self) -> list[RepEvent]:
        """A appeler en fin de video : cloture une rep encore en attente."""
        event = self.counter.finish()
        return event if isinstance(event, list) else ([event] if event else [])
