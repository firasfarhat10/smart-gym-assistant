"""Lissage temporel des landmarks et gestion des landmarks peu visibles.

Filtre One-Euro (Casiez, Roussel, Vogel, CHI 2012) : un passe-bas dont la
frequence de coupure augmente avec la vitesse.
  * mouvement lent   -> coupure basse -> on supprime le tremblement ;
  * mouvement rapide -> coupure haute -> peu de retard.
Une moyenne mobile, elle, impose le meme retard partout.
"""
from __future__ import annotations

import numpy as np

from .pose_estimator import PoseFrame


def _alpha(cutoff_hz, dt: float):
    """Coefficient du passe-bas : proche de 1 = on suit la mesure, 0 = on fige."""
    r = 2.0 * np.pi * cutoff_hz * dt
    return r / (r + 1.0)


class OneEuroFilter:
    """One-Euro vectorise : chaque coordonnee est filtree independamment.

    min_cutoff (Hz) : plus petit = plus lisse au repos.
    beta            : plus grand = moins de retard en mouvement.
    d_cutoff (Hz)   : lissage de l'estimation de vitesse.
    """

    def __init__(self, min_cutoff: float = 2.0, beta: float = 3.0, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self._x = self._dx = None

    def __call__(self, x: np.ndarray, dt: float) -> np.ndarray:
        x = np.asarray(x, float)
        if self._x is None:
            self._x, self._dx = x.copy(), np.zeros_like(x)
            return x.copy()
        # Coordonnee nouvelle ou revenue apres une perte : on repart de la mesure.
        restart = ~np.isfinite(self._x) & np.isfinite(x)
        self._x[restart], self._dx[restart] = x[restart], 0.0
        dt = max(dt, 1e-6)
        dx = (x - self._x) / dt
        self._dx = self._dx + _alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        self._x = self._x + _alpha(cutoff, dt) * (x - self._x)
        return self._x.copy()


class LandmarkSmoother:
    """Applique la politique de visibilite puis le filtre One-Euro.

    Landmark sous min_visibility :
      1. occlusion breve (max_hold_s) : on garde sa derniere position fiable ;
      2. au-dela, il est marque reliable=False. MediaPipe devine encore sa position
         d'apres le reste du corps : utile pour COMPTER (les deux jambes bougent
         ensemble), pas assez sur pour JUGER la forme.
    """

    def __init__(self, min_visibility: float = 0.5, max_hold_s: float = 0.3,
                 enabled: bool = True, min_cutoff: float = 2.0, beta: float = 3.0):
        self.min_visibility, self.max_hold_s, self.enabled = min_visibility, max_hold_s, enabled
        self._filter_args = (min_cutoff, beta)
        self.reset()

    def reset(self) -> None:
        self._world = OneEuroFilter(*self._filter_args)
        self._image = OneEuroFilter(*self._filter_args)
        self._last: PoseFrame | None = None  # derniere sortie
        self._scale: float | None = None  # pixels par metre
        self._seen: np.ndarray | None = None  # dernier instant fiable de chaque landmark

    def __call__(self, pose: PoseFrame) -> PoseFrame:
        ok = (pose.visibility >= self.min_visibility) & np.isfinite(pose.world).all(axis=1)
        image, world = pose.image.copy(), pose.world.copy()
        if self._seen is None:
            self._seen = np.full(len(ok), -np.inf)
        self._seen[ok] = pose.t

        hold = ~ok & (pose.t - self._seen <= self.max_hold_s)
        if self._last is not None:
            image[hold], world[hold] = self._last.image[hold], self._last.world[hold]

        if self.enabled:
            dt = pose.t - self._last.t if self._last is not None else 1 / 30
            world = self._world(world, dt)
            # L'image ne sert qu'au dessin. On divise les pixels par une echelle fixee
            # a la 1re detection : memes reglages quelle que soit la resolution.
            if self._scale is None:
                self._scale = self._pixels_per_meter(image, world)
            if self._scale is not None:
                image = self._image(image / self._scale, dt) * self._scale
        out = PoseFrame(pose.t, image, world, pose.visibility.copy(), ok | hold)
        self._last = out
        return out

    @staticmethod
    def _pixels_per_meter(image: np.ndarray, world: np.ndarray) -> float | None:
        """Etendue du corps en pixels / etendue en metres (None si pas de pose)."""
        ok = np.isfinite(world).all(axis=1) & np.isfinite(image).all(axis=1)
        if ok.sum() < 2:
            return None
        px = np.linalg.norm(np.ptp(image[ok], axis=0))
        m = np.linalg.norm(np.ptp(world[ok, :2], axis=0))
        return float(px / m) if px > 0 and m > 0 else None
