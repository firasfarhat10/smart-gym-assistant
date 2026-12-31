"""Reconnaissance de l'exercice par regles geometriques, sans apprentissage.

Pourquoi pas un reseau ? Trois exercices se separent avec trois mesures lisibles.
Des regles n'ont besoin d'aucun entrainement et chaque decision s'explique.

L'arbre de decision, applique aux images d'une repetition :
  1. mains au niveau des chevilles, genoux stables -> pompe
  2. sinon, genoux visibles et qui flechissent     -> squat
  3. sinon, coudes flechissent                     -> curl
       (mains au-dessus de la tete                 -> inconnu : developpe epaules)
  4. sinon                                         -> inconnu

La hauteur des mains a remplace l'inclinaison du torse : une pompe filmee de face
a une profondeur mal estimee, donc une inclinaison fausse.
"""
from __future__ import annotations

import numpy as np

UNKNOWN = "unknown"


def _amplitude(rows: list[dict], *keys: str) -> float:
    """Plus grande amplitude (centiles 5-95, insensible aux pics isoles) parmi keys."""
    best = 0.0
    for key in keys:
        x = np.array([r[key] for r in rows])
        x = x[np.isfinite(x)]
        if len(x) >= 3:
            best = max(best, float(np.subtract(*np.percentile(x, [95, 5]))))
    return best


def _finite(rows: list[dict], key: str) -> np.ndarray:
    x = np.array([r[key] for r in rows])
    return x[np.isfinite(x)]


def recognize(rows: list[dict], floor_m: float = 0.20, stable_knee_deg: float = 60.0,
              knee_deg: float = 25.0, elbow_deg: float = 12.0) -> str:
    """Nom de l'exercice visible dans rows (sorties de frame_features)."""
    height = _finite(rows, "hand_height")
    if len(height) < 3:
        return UNKNOWN
    knee = _amplitude(rows, "any_knee")
    elbow = _amplitude(rows, "any_elbow_left", "any_elbow_right")
    if np.median(height) < floor_m and knee < stable_knee_deg:
        return "push_up" if elbow >= elbow_deg else UNKNOWN
    # Jambes hors cadre : MediaPipe les invente. On exige un genou vraiment visible.
    if knee >= knee_deg and len(_finite(rows, "knee_both")) >= 0.2 * len(rows):
        return "squat"
    if elbow >= elbow_deg:
        above = _finite(rows, "wrist_above_nose")
        if len(above) and np.percentile(above, 90) > 0:
            return UNKNOWN
        return "bicep_curl"
    return UNKNOWN
