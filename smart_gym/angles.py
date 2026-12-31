"""Geometrie : angles articulaires et orientation de la personne.

Un angle est un rapport : il ne change pas si la personne s'eloigne ou si la
resolution change. Il est mesure sur les landmarks 3D ("world"), car en 2D un
genou flechi vu de face parait presque tendu (raccourci de perspective).
"""
from __future__ import annotations

import math

import numpy as np

from .pose_estimator import LANDMARKS, PoseFrame

SIDES = ("left", "right")


def angle_deg(a, b, c) -> float:
    """Angle ABC en degres (sommet B), entre 0 et 180. NaN si non mesurable.

    Produit scalaire : cos(angle) = BA.BC / (|BA| |BC|). Marche en 2D et en 3D.
    """
    # float + math : ~5 fois plus rapide que NumPy sur des vecteurs de 3 valeurs
    ba = [float(x) - float(y) for x, y in zip(a, b)]
    bc = [float(x) - float(y) for x, y in zip(c, b)]
    norm = math.hypot(*ba) * math.hypot(*bc)
    if not math.isfinite(norm) or norm < 1e-9:
        return float("nan")
    # Bornes : les arrondis peuvent donner 1.0000001, hors du domaine d'acos.
    cosine = sum(x * y for x, y in zip(ba, bc)) / norm
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _mean(values) -> float:
    """Moyenne en ignorant les NaN (cote cache). NaN si rien n'est mesurable."""
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def joint_angle(pose: PoseFrame, side: str, joints: list[str], space: str = "world") -> float:
    """Angle d'une articulation d'un cote, ex. ("left", [hip, knee, ankle]).

    space : "world" (3D) ou "image" (2D, en pixels).
    """
    points = pose.world if space == "world" else pose.image
    a, b, c = (points[LANDMARKS[f"{side}_{j}"]] for j in joints)
    return angle_deg(a, b, c)


def fused_angle(pose: PoseFrame, joints: list[str], space: str = "world") -> float:
    """Moyenne des angles gauche et droit, pour un mouvement symetrique.

    De profil, le cote cache est devine par le modele. On le garde quand meme :
    sur data/dev, la moyenne simple compte mieux que le seul cote visible.
    """
    return _mean([joint_angle(pose, s, joints, space) for s in SIDES])


def body_yaw_deg(pose: PoseFrame) -> float:
    """Rotation du corps par rapport a la camera : 0 = de face/dos, 90 = de profil.

    De face, la ligne des epaules est parallele a l'image (axe x) ;
    de profil, elle s'enfonce dans la profondeur (axe z).
    """
    left, right = (pose.world[LANDMARKS[f"{s}_shoulder"]] for s in SIDES)
    seen = [np.isfinite(p).all() for p in (left, right)]
    if not all(seen):
        # Une seule epaule visible : l'autre est cachee par le corps, donc profil.
        return 90.0 if any(seen) else float("nan")
    d = left - right
    return float(np.degrees(np.arctan2(abs(d[2]), abs(d[0]))))


def view_from_yaw(yaw: float, front_max: float = 35.0, side_min: float = 55.0) -> str:
    """'front', 'side', 'oblique' ou 'unknown'."""
    if not np.isfinite(yaw):
        return "unknown"
    if yaw <= front_max:
        return "front"
    return "side" if yaw >= side_min else "oblique"


VERTICAL = np.array([0.0, -1.0, 0.0])  # l'axe y de MediaPipe pointe vers le bas


def _hip_offset(shoulder, hip, ankle) -> float:
    """Ecart vertical hanche / ligne epaule-cheville, en fraction de cette ligne.

    Positif : hanche trop basse (dos creuse). Negatif : hanche trop haute.
    """
    line = ankle - shoulder
    length2 = float(np.dot(line, line))
    if not np.isfinite(length2) or length2 < 1e-6:
        return float("nan")
    projection = shoulder + np.dot(hip - shoulder, line) / length2 * line
    return float((hip[1] - projection[1]) / np.sqrt(length2))


def frame_features(pose: PoseFrame) -> dict[str, float]:
    """Toutes les mesures d'une image. Une mesure impossible vaut NaN.

    La reconnaissance et le retour de forme n'utilisent que ce dictionnaire.
    """
    # Reconnaissance : tous les landmarks, meme devines (il suffit d'une tendance).
    w = {name: pose.world[i] for name, i in LANDMARKS.items()}
    f = {"t": pose.t,
         "any_knee": fused_angle(pose, ["hip", "knee", "ankle"]),
         "any_elbow_left": joint_angle(pose, "left", ["shoulder", "elbow", "wrist"]),
         "any_elbow_right": joint_angle(pose, "right", ["shoulder", "elbow", "wrist"]),
         # Hauteur des mains au-dessus des chevilles, en metres (y pointe vers le bas).
         "hand_height": _mean([w[f"{s}_ankle"][1] for s in SIDES]) - _mean([w[f"{s}_wrist"][1] for s in SIDES]),
         # Profondeur, en cm. Mieux qu'un angle : peu sensible a la camera.
         "hip_above_knee_cm": 100 * _mean([w[f"{s}_knee"][1] - w[f"{s}_hip"][1] for s in SIDES]),
         "shoulder_above_wrist_cm": 100 * _mean([w[f"{s}_wrist"][1] - w[f"{s}_shoulder"][1] for s in SIDES])}
    # Forme : seulement les landmarks fiables.
    pose = pose.reliable_only()
    p = {name: pose.world[i] for name, i in LANDMARKS.items()}
    f["yaw"] = body_yaw_deg(pose)
    for joint, chain in (("knee", ["hip", "knee", "ankle"]), ("elbow", ["shoulder", "elbow", "wrist"])):
        for s in SIDES:
            f[f"{joint}_{s}"] = joint_angle(pose, s, chain)
        f[f"{joint}_both"] = fused_angle(pose, chain)
    for s in SIDES:  # bras par rapport au torse : 0 = coude colle au corps
        f[f"upper_arm_{s}"] = angle_deg(p[f"{s}_hip"], p[f"{s}_shoulder"], p[f"{s}_elbow"])
    f["upper_arm_both"] = _mean([f["upper_arm_left"], f["upper_arm_right"]])
    # Inclinaison du torse : 0 = vertical, 90 = horizontal.
    f["torso_lean"] = _mean([angle_deg(p[f"{s}_shoulder"], p[f"{s}_hip"], p[f"{s}_hip"] + VERTICAL)
                             for s in SIDES])
    f["hip_offset"] = _mean([_hip_offset(p[f"{s}_shoulder"], p[f"{s}_hip"], p[f"{s}_ankle"]) for s in SIDES])
    ankles = abs(p["left_ankle"][0] - p["right_ankle"][0])
    knees = abs(p["left_knee"][0] - p["right_knee"][0])
    f["knee_ankle_ratio"] = float(knees / ankles) if ankles > 0.05 else float("nan")
    # Plus petit y = plus haut. Positif : poignet au-dessus du nez.
    f["wrist_above_nose"] = _mean([p["nose"][1] - p[f"{s}_wrist"][1] for s in SIDES])
    return f
