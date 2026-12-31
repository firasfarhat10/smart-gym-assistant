"""Seance : assemble tous les modules et garde l'historique des repetitions.

pose -> lissage -> mesures -> compteurs -> reconnaissance -> forme -> export

Mode manuel : un seul exercice, choisi par l'utilisateur.
Mode auto   : les compteurs de tous les exercices tournent en parallele. Quand
l'un annonce une rep, on reconnait l'exercice sur l'intervalle de CETTE rep :
  * la 1re rep confirmee choisit l'exercice courant ;
  * pour en changer, il faut SWITCH_REPS reps confirmees d'affilee d'un autre
    exercice (encore une hysteresis). Elles sont alors ajoutees apres coup : aucune
    rep n'est perdue, et une image mal analysee ne fait pas changer d'exercice.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .angles import frame_features
from .exercise_config import ExerciseConfig, ExerciseTracker, available_exercises, load_exercise
from .exercise_recognizer import recognize
from .form_feedback import FormReport, evaluate_form
from .pose_estimator import PoseFrame
from .rep_counter import RepEvent
from .smoothing import LandmarkSmoother

AUTO = "auto"
BUFFER_S = 30.0        # memoire des mesures : plus long que la plus longue rep
MIN_SPEED_FRAMES = 4   # images necessaires entre 25 % et 75 % pour estimer une vitesse
SWITCH_REPS = 2        # reps confirmees pour changer d'exercice en mode auto
FATIGUE_LOSS = 20.0    # % de perte de vitesse a partir duquel on previent


@dataclass
class RepRecord:
    """Une ligne de l'export."""
    number: int | None     # None : rep partielle, non comptee
    exercise: str
    side: str
    t_start: float
    t_end: float
    duration: float
    angle_min: float
    angle_max: float
    complete: bool
    view: str
    score: int | None
    speed: float | None         # vitesse angulaire de la phase d'effort (deg/s)
    speed_loss: float | None    # perte (%) par rapport a la meilleure des 3 premieres
    messages: str
    not_evaluated: str


def concentric_speed(rep: RepEvent, rows: list[dict], cfg: ExerciseConfig) -> float | None:
    """Vitesse moyenne entre 25 % et 75 % de l'amplitude, pendant l'effort.

    On ignore le debut et la fin, ou la personne marque souvent une pause.
    """
    after = cfg.concentric == "extension"  # l'effort suit ou precede la flexion maximale
    pts = [(r["t"], r[f"{cfg.name}_{rep.side}"]) for r in rows
           if (r["t"] >= rep.t_peak if after else r["t"] <= rep.t_peak)]
    pts = [(t, a) for t, a in pts if np.isfinite(a)]
    amplitude = rep.angle_max - rep.angle_min
    if len(pts) < 3 or amplitude <= 0:
        return None
    if not after:
        pts = [(-t, a) for t, a in reversed(pts)]  # on se ramene au cas d'une montee
    level = [(a - rep.angle_min) / amplitude for _, a in pts]
    high = next((i for i, x in enumerate(level) if x >= 0.75), None)
    if not high:
        return None
    low = max((i for i in range(high) if level[i] <= 0.25), default=None)
    if low is None or high - low < MIN_SPEED_FRAMES:
        return None  # trop peu d'images (video a 15 FPS) : vitesse non mesurable
    dt = pts[high][0] - pts[low][0]
    return (pts[high][1] - pts[low][1]) / dt if dt > 0 else None


class WorkoutSession:
    def __init__(self, exercise: str = AUTO, smoothing: bool = True):
        names = available_exercises() if exercise == AUTO else [exercise]
        self.mode = exercise
        self.trackers = {n: ExerciseTracker(load_exercise(n)) for n in names}
        self.smoother = LandmarkSmoother(enabled=smoothing)
        self.records: list[RepRecord] = []
        self.rows: deque[dict] = deque()
        self.current: str | None = None if exercise == AUTO else exercise
        self.last_report: FormReport | None = None
        self._waiting: list[tuple[str, RepEvent, list[dict]]] = []  # reps d'un autre exercice
        self._frames = self._detected = 0

    # --- lecture de l'etat (interface) ---
    def count(self, exercise: str | None = None) -> int:
        name = exercise or self.current
        return sum(r.complete and r.exercise == name for r in self.records)

    @property
    def tracker(self) -> ExerciseTracker | None:
        return self.trackers.get(self.current) if self.current else None

    @property
    def main_exercise(self) -> str:
        """Exercice reconnu a l'echelle de la video : le plus de reps completes."""
        votes = Counter(r.exercise for r in self.records if r.complete)
        return votes.most_common(1)[0][0] if votes else "unknown"

    # --- traitement ---
    def update(self, raw: PoseFrame) -> tuple[PoseFrame, list[RepRecord]]:
        """Traite une image. Renvoie la pose lissee et les reps terminees."""
        pose = self.smoother(raw)
        self._frames, self._detected = self._frames + 1, self._detected + raw.detected
        self.rows.append(frame_features(pose))
        while self.rows[0]["t"] < pose.t - BUFFER_S:
            self.rows.popleft()
        new = []
        for name, tracker in self.trackers.items():
            reps = tracker.update(pose)
            for side, angle in tracker.angles.items():  # signal de comptage, pour la vitesse
                self.rows[-1][f"{name}_{side}"] = angle
            new += self._accept(name, reps)
        return pose, new

    def finish(self) -> list[RepRecord]:
        """Fin de la video : cloture les reps encore en attente."""
        return [r for name, tracker in self.trackers.items() for r in self._accept(name, tracker.finish())]

    def _accept(self, name: str, reps: list[RepEvent]) -> list[RepRecord]:
        records = []
        for rep in reps:
            rows = [r for r in self.rows if rep.t_start <= r["t"] <= rep.t_end]
            if self.mode == AUTO:
                seen = recognize(rows)
                if name != self.current:
                    if seen != name:
                        continue  # fausse rep : ce n'est pas l'exercice visible
                    self._waiting = [w for w in self._waiting if w[0] == name] + [(name, rep, rows)]
                    # Le 2e bras d'un curl (side "both") confirme la meme rep, pas une nouvelle.
                    bilateral = self.trackers[name].config.bilateral
                    confirmed = sum(not (bilateral and w[1].side == "both") for w in self._waiting)
                    if self.current is not None and confirmed < SWITCH_REPS:
                        continue
                    self.current = name
                    waiting, self._waiting = self._waiting, []
                    records += [self._record(e, r, self.trackers[name].config) for _, e, r in waiting]
                    continue
                if seen == name:
                    self._waiting = []  # l'exercice courant est confirme
            records.append(self._record(rep, rows, self.trackers[name].config))
        return records

    def _record(self, rep: RepEvent, rows: list[dict], cfg: ExerciseConfig) -> RepRecord:
        # Deux bras ensemble : le 2e bras complete la rep deja comptee, sans doublon.
        if cfg.bilateral and rep.complete and rep.side == "both":
            return self._merge_second_arm(rep, cfg)
        report = evaluate_form(rep, rows, cfg.form)
        speed = concentric_speed(rep, rows, cfg) if rep.complete else None
        messages = report.messages if rep.complete else ["Amplitude insuffisante : rep non comptée"]
        record = RepRecord(
            number=self.count(cfg.name) + 1 if rep.complete else None,
            exercise=cfg.name, side=rep.side,
            t_start=round(rep.t_start, 2), t_end=round(rep.t_end, 2), duration=round(rep.duration, 2),
            angle_min=round(rep.angle_min, 1), angle_max=round(rep.angle_max, 1),
            complete=rep.complete, view=report.view,
            score=report.score if rep.complete else None,
            speed=round(speed, 1) if speed else None,
            speed_loss=self._speed_loss(cfg.name, rep.side, speed),
            messages=" | ".join(messages), not_evaluated=", ".join(report.not_evaluated))
        self.records.append(record)
        self.last_report = report
        return record

    def _merge_second_arm(self, rep: RepEvent, cfg: ExerciseConfig) -> RepRecord:
        record = next(r for r in reversed(self.records) if r.exercise == cfg.name and r.complete)
        record.side = "both"
        return record

    def _speed_loss(self, exercise: str, side: str, speed: float | None) -> float | None:
        """Indicateur de fatigue : perte par rapport a la meilleure des 3 premieres reps."""
        if not speed:
            return None
        ref = [r.speed for r in self.records if r.exercise == exercise and r.speed
               and (r.side == side or "both" in (r.side, side))][:3]
        return round(100 * (1 - speed / max(ref)), 1) if len(ref) == 3 else None

    # --- bilan ---
    def summary(self) -> dict:
        exercises = {}
        for name in sorted({r.exercise for r in self.records}):
            done = [r for r in self.records if r.exercise == name and r.complete]
            scores = [r.score for r in done if r.score is not None]
            advice = Counter(m for r in done for m in r.messages.split(" | ") if m)
            losses = [r.speed_loss for r in done if r.speed_loss is not None]
            # Fatigue : confirmee par 2 reps de suite, une seule peut etre un hasard.
            tired = next((a.number for a, b in zip(done, done[1:])
                          if min(a.speed_loss or 0, b.speed_loss or 0) >= FATIGUE_LOSS), None)
            exercises[name] = {
                "reps": len(done),
                "partial_reps": sum(r.exercise == name and not r.complete for r in self.records),
                "mean_score": round(float(np.mean(scores)), 1) if scores else None,
                "mean_duration_s": round(float(np.mean([r.duration for r in done])), 2) if done else None,
                "max_speed_loss_pct": max(losses) if losses else None,
                "fatigue_from_rep": tired,
                "main_advice": [m for m, _ in advice.most_common(2)],
            }
        return {"mode": self.mode, "main_exercise": self.main_exercise,
                "frames": self._frames, "frames_with_pose": self._detected, "exercises": exercises}

    def export(self, prefix: str | Path) -> tuple[Path, Path]:
        """Ecrit <prefix>_reps.csv et <prefix>_summary.json."""
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        reps, summary = (prefix.with_name(prefix.name + s) for s in ("_reps.csv", "_summary.json"))
        with open(reps, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, RepRecord.__dataclass_fields__)
            writer.writeheader()
            writer.writerows(asdict(r) for r in self.records)
        summary.write_text(json.dumps({**self.summary(), "reps": [asdict(r) for r in self.records]},
                                      indent=2, ensure_ascii=False), encoding="utf-8")
        return reps, summary
