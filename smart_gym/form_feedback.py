"""Retour sur la forme : regles lisibles et score sur 100 par repetition.

Chaque regle compare UNE mesure a deux bornes ecrites dans le YAML :
  qualite = 1 a "good", 0 a "bad", lineaire entre les deux.
Score = moyenne des qualites, ponderee par les poids des regles MESURABLES.
Une regle non mesurable (mauvaise vue, landmark cache) ne coute aucun point :
elle est affichee "non evaluable" au lieu d'inventer un jugement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .angles import view_from_yaw
from .rep_counter import RepEvent


@dataclass(frozen=True)
class RuleResult:
    name: str
    value: float
    quality: float | None  # None : non evaluable
    message: str           # conseil, vide si la regle est respectee


@dataclass(frozen=True)
class FormReport:
    score: int | None
    view: str
    rules: list[RuleResult]

    @property
    def messages(self) -> list[str]:
        return [r.message for r in self.rules if r.message]

    @property
    def not_evaluated(self) -> list[str]:
        return [r.name for r in self.rules if r.quality is None]


def _values(rows: list[dict], key: str) -> np.ndarray:
    x = np.array([r[key] for r in rows], float)
    x = x[np.isfinite(x)]
    # Une mesure vue sur moins de la moitie de la rep n'est pas fiable.
    return x if len(x) >= max(3, len(rows) / 2) else np.array([])


def _pct(x: np.ndarray, q: float) -> float:
    """Centile plutot que min/max : une image aberrante ne change pas le verdict."""
    return float(np.percentile(x, q)) if len(x) else float("nan")


def rep_is_upright(rows: list[dict]) -> bool:
    height = _values(rows, "hand_height")
    return len(height) > 0 and float(np.median(height)) > 0.2


def compute_metrics(rep: RepEvent, rows: list[dict]) -> dict[str, float]:
    """Mesures d'une repetition, a partir des images entre t_start et t_end."""
    lean, hip = _values(rows, "torso_lean"), _values(rows, "hip_offset")
    if rep_is_upright(rows):
        lean = lean[lean <= 100]  # buste sous l'horizontale debout : pose ratee, on ignore
    arm = _values(rows, f"upper_arm_{rep.side}")
    near_peak = [r for r in rows if abs(r["t"] - rep.t_peak) <= 0.25]
    return {
        "angle_min": rep.angle_min,
        "angle_max": rep.angle_max,
        "duration": rep.duration,
        "torso_lean_max": _pct(lean, 95),
        "torso_lean_range": _pct(lean, 95) - _pct(lean, 5),
        "hip_offset_max": _pct(hip, 90),
        "hip_offset_min": _pct(hip, 10),
        "upper_arm_range": _pct(arm, 95) - _pct(arm, 5),
        # Point le plus bas : centile 10 des hauteurs autour de la flexion maximale.
        "hip_above_knee_cm": _pct(_values(near_peak, "hip_above_knee_cm"), 10),
        "shoulder_above_wrist_cm": _pct(_values(near_peak, "shoulder_above_wrist_cm"), 10),
        "knee_ankle_ratio": _pct(_values(near_peak, "knee_ankle_ratio"), 50),
    }


def evaluate_form(rep: RepEvent, rows: list[dict], rules: list[dict]) -> FormReport:
    yaw = _values(rows, "yaw")
    view = view_from_yaw(_pct(yaw, 50))
    metrics = compute_metrics(rep, rows)
    results, total, weights = [], 0.0, 0.0
    for rule in rules:
        value = metrics[rule["metric"]]
        if view not in rule["views"] or not np.isfinite(value):
            results.append(RuleResult(rule["name"], value, None, ""))
            continue
        quality = float(np.clip((value - rule["bad"]) / (rule["good"] - rule["bad"]), 0, 1))
        total, weights = total + quality * rule["weight"], weights + rule["weight"]
        results.append(RuleResult(rule["name"], value, quality,
                                  rule["message"] if quality < 0.5 else ""))
    score = round(100 * total / weights) if weights else None
    return FormReport(score, view, results)
