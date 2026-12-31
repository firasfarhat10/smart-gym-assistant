"""Comptage des repetitions par machine a etats a seuils RELATIFS.

Squat, pompe et curl suivent le meme cycle : EXTENDED -> FLEXED -> EXTENDED
(articulation tendue, flechie, puis tendue).

Pourquoi pas des seuils fixes ("flechi sous 110 deg") ? Sur data/dev, l'angle
mesure en position tendue ou flechie change beaucoup selon la personne et la
camera : la version a seuils fixes ne comptait juste que 4 clips sur 24.
On mesure donc le MOUVEMENT depuis le dernier extremum :
  * l'angle a baisse d'au moins swing_deg depuis son maximum -> FLEXED ;
  * l'angle a remonte d'au moins swing_deg depuis son minimum -> rep faite.
C'est toujours une hysteresis (il faut un vrai demi-tour de swing_deg pour changer
d'etat), mais elle s'adapte seule a chaque personne.

Autres protections contre les faux positifs :
  * mediane glissante courte : supprime les sauts d'une ou deux images ;
  * duree minimale de phase et de rep ;
  * une rep bien plus petite que les precedentes est "partielle", non comptee.
Toutes les durees sont en temps VIDEO (t), jamais en horloge du PC.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from statistics import median


class Phase(Enum):
    EXTENDED = "extended"  # tendu : debout, bras tendus
    FLEXED = "flexed"      # flechi : bas du squat, bas de la pompe, haut du curl


@dataclass(frozen=True)
class RepConfig:
    """Reglages d'un exercice (angles en degres, durees en secondes)."""
    swing_deg: float              # demi-tour minimal pour changer d'etat
    median_s: float = 0.30        # fenetre de la mediane glissante
    min_phase_s: float = 0.13
    min_rep_s: float = 0.50
    max_lost_s: float = 1.50      # pose perdue plus longtemps : cycle abandonne
    settle_s: float = 0.30        # extension stable : la rep est terminee
    partial_ratio: float = 0.35   # amplitude / amplitude habituelle

    def __post_init__(self):
        if self.swing_deg <= 0:
            raise ValueError("swing_deg doit etre positif")


@dataclass(frozen=True)
class RepEvent:
    """Un cycle termine. complete=False : amplitude insuffisante, NON compte."""
    t_start: float    # debut de la flexion
    t_peak: float     # flexion maximale
    t_end: float      # retour en extension
    angle_min: float
    angle_max: float
    complete: bool = True
    side: str = "both"

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start

    @property
    def amplitude(self) -> float:
        return self.angle_max - self.angle_min


class RepCounter:
    """Compte les cycles sur UN signal d'angle."""

    def __init__(self, config: RepConfig, side: str = "both"):
        self.cfg, self.side = config, side
        self.count = self.partial_count = 0
        self._amplitudes: list[float] = []  # reps completes, pour juger les partielles
        self._reset()

    def _reset(self) -> None:
        self.phase = Phase.EXTENDED
        self._window: deque[tuple[float, float]] = deque()
        self._last_t: float | None = None
        self._turn_t: float | None = None   # debut du demi-tour en cours de validation
        self._high, self._low = -math.inf, math.inf
        self._t_start = self._t_peak = 0.0
        self._rising: dict | None = None    # rep acquise, en attente de l'extension finale

    def update(self, t: float, angle: float) -> RepEvent | None:
        """Ajoute une mesure. Renvoie un RepEvent quand un cycle est termine."""
        if not math.isfinite(angle):
            return None
        event = None
        if self._last_t is not None and t - self._last_t > self.cfg.max_lost_s:
            event = self.finish()
            self._reset()
        self._last_t = t
        self._window.append((t, angle))
        while self._window[0][0] < t - self.cfg.median_s:
            self._window.popleft()
        angle = median(a for _, a in self._window)

        if self.phase is Phase.EXTENDED:
            return self._extended(t, angle) or event
        self._flexed(t, angle)
        return event

    def _extended(self, t: float, a: float) -> RepEvent | None:
        cfg, event = self.cfg, None
        if self._rising:  # la rep est acquise, on attend la fin de la remontee
            r = self._rising
            if a > r["max"] + 1.0:
                r["max"], r["t_end"] = a, t
            if t - r["t_end"] >= cfg.settle_s or r["max"] - a >= cfg.swing_deg / 3:
                event = self.finish()
        self._high = max(self._high, a)
        if self._high - a < cfg.swing_deg / 3:
            self._t_start = t  # encore tendu : la prochaine flexion n'a pas commence
        if self._confirmed(t, self._high - a >= cfg.swing_deg):
            self.phase, self._low, self._t_peak = Phase.FLEXED, a, t
        return event

    def _flexed(self, t: float, a: float) -> None:
        if a < self._low:
            self._low, self._t_peak = a, t
        if self._confirmed(t, a - self._low >= self.cfg.swing_deg):
            self._rising = dict(t_start=self._t_start, t_peak=self._t_peak, t_end=t,
                                min=self._low, max=a, before=self._high)
            self.phase, self._high = Phase.EXTENDED, a

    def _confirmed(self, t: float, condition: bool) -> bool:
        """Vrai si la condition tient depuis min_phase_s."""
        if not condition:
            self._turn_t = None
            return False
        if self._turn_t is None:
            self._turn_t = t
        if t - self._turn_t < self.cfg.min_phase_s:
            return False
        self._turn_t = None
        return True

    def finish(self) -> RepEvent | None:
        """Cloture la rep en attente (extension atteinte, ou fin de la video)."""
        r, self._rising = self._rising, None
        if r is None or r["t_end"] - r["t_start"] < self.cfg.min_rep_s:
            return None
        event = RepEvent(r["t_start"], r["t_peak"], r["t_end"], r["min"], max(r["max"], r["before"]),
                         True, self.side)
        usual = median(self._amplitudes[-5:]) if len(self._amplitudes) >= 3 else None
        if usual and event.amplitude < self.cfg.partial_ratio * usual:
            self.partial_count += 1
            return replace(event, complete=False)
        self.count += 1
        self._amplitudes.append(event.amplitude)
        return event


class BilateralRepCounter:
    """Curl : un compteur par bras.

    Curl a la barre (deux bras ensemble) : gauche + droite = UNE rep.
    Curl alterne                         : chaque bras compte une rep.
    On fusionne deux reps opposees si leurs intervalles se recouvrent d'au moins
    min_overlap (rapporte a la plus courte).
    """

    def __init__(self, config: RepConfig, min_overlap: float = 0.6):
        self.left, self.right = RepCounter(config, "left"), RepCounter(config, "right")
        self.min_overlap = min_overlap
        self.count = 0
        self._pending: dict[str, RepEvent | None] = {"left": None, "right": None}

    @property
    def partial_count(self) -> int:
        return self.left.partial_count + self.right.partial_count

    def update(self, t: float, left: float, right: float) -> list[RepEvent]:
        return self._merge([self.left.update(t, left), self.right.update(t, right)])

    def finish(self) -> list[RepEvent]:
        return self._merge([self.left.finish(), self.right.finish()])

    def _merge(self, found: list[RepEvent | None]) -> list[RepEvent]:
        events = []
        for event in filter(None, found):
            if event.complete:
                other = "right" if event.side == "left" else "left"
                twin = self._pending[other]
                if twin is not None and self._overlap(event, twin) >= self.min_overlap:
                    self._pending[other] = None  # meme rep, deja comptee par l'autre bras
                    events.append(replace(event, side="both"))
                    continue
                self.count += 1
                self._pending[event.side] = event
            events.append(event)
        return events

    @staticmethod
    def _overlap(a: RepEvent, b: RepEvent) -> float:
        common = min(a.t_end, b.t_end) - max(a.t_start, b.t_start)
        return max(0.0, common) / max(min(a.duration, b.duration), 1e-6)
