"""Analyse d'une video de bout en bout, partagee par l'interface et les scripts."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .pose_estimator import PoseEstimator, PoseFrame, VideoSource
from .session import AUTO, WorkoutSession
from .visualizer import annotate


@dataclass
class Analysis:
    session: WorkoutSession
    frames: int = 0
    seconds: float = 0.0                 # temps de calcul (pose + metier), sans le dessin
    curve: list[dict] = field(default_factory=list)  # angles de comptage dans le temps
    portrait: bool = False               # video verticale (telephone)

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0


class VideoWriter:
    """Ecrit un MP4 H.264, lisible dans un navigateur (ce qu'OpenCV ne garantit pas)."""

    def __init__(self, path: str | Path, fps: float):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path, self.fps, self._gen = str(path), fps, None

    def write(self, frame_bgr: np.ndarray) -> None:
        import imageio_ffmpeg
        h, w = (d - d % 2 for d in frame_bgr.shape[:2])  # H.264 exige des dimensions paires
        if self._gen is None:
            self._gen = imageio_ffmpeg.write_frames(self.path, (w, h), pix_fmt_in="bgr24", fps=self.fps,
                                                    codec="libx264", macro_block_size=2, quality=6)
            self._gen.send(None)
        self._gen.send(np.ascontiguousarray(frame_bgr[:h, :w]).tobytes())

    def close(self) -> None:
        if self._gen is not None:
            self._gen.close()


def analyze(source: str | int, exercise: str = AUTO, smoothing: bool = True,
            output: str | Path | None = None,
            on_frame: Callable[[int, int, np.ndarray, WorkoutSession], bool | None] | None = None,
            result: Analysis | None = None) -> Analysis:
    """on_frame(numero, total, image annotee, seance) : renvoyer False arrete l'analyse.

    result : objet a remplir. L'interface le garde pour ne rien perdre si on l'interrompt.
    """
    result = result or Analysis(WorkoutSession(exercise, smoothing))
    session, writer = result.session, None
    try:
        with VideoSource(source) as video, PoseEstimator() as estimator:
            if output:
                writer = VideoWriter(output, video.fps)
            for t, frame in video:
                start = time.perf_counter()
                pose, _ = session.update(estimator.process(t, frame))
                result.seconds += time.perf_counter() - start
                result.frames += 1
                result.portrait = frame.shape[0] > frame.shape[1]
                if session.tracker:
                    result.curve.append({"t": round(t, 3), "exercise": session.current,
                                         **{k: float(v) for k, v in session.tracker.angles.items()}})
                if writer or on_frame:
                    image = annotate(frame, pose, session)
                    if writer:
                        writer.write(image)
                    if on_frame and on_frame(result.frames, video.n_frames, image, session) is False:
                        break
    finally:
        if writer:
            writer.close()
    session.finish()
    return result


def read_poses(path: str | Path) -> tuple[list[PoseFrame], float]:
    """Poses brutes d'une video et temps de calcul, pour rejouer plusieurs reglages."""
    poses, seconds = [], 0.0
    with VideoSource(str(path)) as video, PoseEstimator() as estimator:
        for t, frame in video:
            start = time.perf_counter()
            poses.append(estimator.process(t, frame))
            seconds += time.perf_counter() - start
    return poses, seconds


def replay(poses: list[PoseFrame], exercise: str = AUTO, smoothing: bool = True) -> tuple[WorkoutSession, float]:
    session, start = WorkoutSession(exercise, smoothing), time.perf_counter()
    for pose in poses:
        session.update(pose)
    session.finish()
    return session, time.perf_counter() - start
