"""Lecture video et detection des landmarks du corps.

Deux responsabilites :
  * VideoSource   : fournit des couples (temps en secondes, image) ;
  * PoseEstimator : transforme une image en PoseFrame (33 landmarks).

Le reste du projet ne depend que de PoseFrame, jamais de MediaPipe directement.
Changer de modele (YOLO-Pose par exemple) ne demande donc que de modifier ce fichier.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Iterator, Union

import cv2
import numpy as np

# Index des landmarks MediaPipe utilises dans le projet (33 au total).
LANDMARKS = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot": 31, "right_foot": 32,
}
N_LANDMARKS = 33


@dataclass
class PoseFrame:
    """Pose d'une personne a un instant donne.

    image : (33, 2) coordonnees en pixels, pour DESSINER.
    world : (33, 3) coordonnees 3D en metres, origine au milieu des hanches,
            pour MESURER les angles (independant de la distance a la camera).
    visibility : (33,) confiance entre 0 et 1.
    reliable : (33,) False si le landmark est cache (position devinee par le modele).
    """
    t: float
    image: np.ndarray
    world: np.ndarray
    visibility: np.ndarray
    reliable: np.ndarray | None = None  # rempli par LandmarkSmoother

    @property
    def detected(self) -> bool:
        return bool(np.isfinite(self.world).any())

    def reliable_only(self) -> "PoseFrame":
        """Copie ou les landmarks caches valent NaN : "non mesurable" plutot qu'invente."""
        if self.reliable is None:
            return self
        image, world = self.image.copy(), self.world.copy()
        image[~self.reliable], world[~self.reliable] = np.nan, np.nan
        return replace(self, image=image, world=world)

    @classmethod
    def empty(cls, t: float) -> "PoseFrame":
        """Pose vide : personne n'a ete detecte sur l'image."""
        return cls(t, np.full((N_LANDMARKS, 2), np.nan),
                   np.full((N_LANDMARKS, 3), np.nan), np.zeros(N_LANDMARKS))


class VideoSource:
    """Fichier video (chemin) ou webcam (entier).

    Le temps vient de la VIDEO et non de l'horloge du PC. Sinon le comptage
    changerait selon la vitesse du processeur (bug mesure dans le repo d'origine).
    """

    def __init__(self, source: Union[str, int], max_side: int = 1920):
        self.max_side = max_side  # seules les videos au-dela de 1080p (4K) sont reduites
        self.is_webcam = isinstance(source, int)
        self.cap = cv2.VideoCapture(source if self.is_webcam else str(source))
        if not self.cap.isOpened():
            raise IOError(f"Impossible d'ouvrir la source video : {source}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1.0 <= fps <= 240.0 else 30.0  # certains fichiers mentent

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        start, last_t = time.monotonic(), -1.0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                return
            if self.is_webcam:
                t = time.monotonic() - start  # en direct, l'horloge EST le temps reel
            else:
                # Horodatage du fichier : correct meme si le FPS varie (telephones).
                t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t <= last_t:  # horodatage absent ou non croissant
                t = last_t + 1.0 / self.fps
            last_t = t
            scale = self.max_side / max(frame.shape[:2])
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            yield t, frame

    @property
    def n_frames(self) -> int:
        """Nombre d'images annonce par le fichier (0 si inconnu)."""
        return 0 if self.is_webcam else max(0, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    def close(self) -> None:
        self.cap.release()

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class PoseEstimator:
    """MediaPipe Pose (BlazePose), modele preentraine, CPU.

    smooth_landmarks=False : MediaPipe possede deja un lissage interne. On le
    coupe pour ne pas lisser deux fois et pour pouvoir mesurer l'apport du notre.
    """

    def __init__(self, min_detection: float = 0.5, min_tracking: float = 0.5):
        import mediapipe as mp  # import local : les tests n'ont pas besoin de MediaPipe
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,  # suivi : la detection complete n'est relancee qu'en cas de perte
            model_complexity=1,       # modele "full", livre dans le paquet (marche hors ligne)
            smooth_landmarks=False,
            min_detection_confidence=min_detection,
            min_tracking_confidence=min_tracking,
        )

    def process(self, t: float, frame_bgr: np.ndarray) -> PoseFrame:
        # OpenCV lit en BGR, MediaPipe attend du RGB.
        result = self._pose.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if result.pose_landmarks is None or result.pose_world_landmarks is None:
            return PoseFrame.empty(t)
        h, w = frame_bgr.shape[:2]
        lm = result.pose_landmarks.landmark
        wl = result.pose_world_landmarks.landmark
        return PoseFrame(
            t=t,
            image=np.array([[p.x * w, p.y * h] for p in lm]),
            world=np.array([[p.x, p.y, p.z] for p in wl]),
            visibility=np.array([p.visibility for p in lm]),
        )

    def close(self) -> None:
        self._pose.close()

    def __enter__(self) -> "PoseEstimator":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
