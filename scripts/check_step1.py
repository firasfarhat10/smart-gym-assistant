"""Verification de l'etape 1 sur une vraie video.

python scripts/check_step1.py --video ma_video.mp4 --exercise bicep_curl
Options : --no-smoothing (comparaison), --csv sortie.csv (courbes d'angle)
"""
import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smart_gym.angles import body_yaw_deg, view_from_yaw  # noqa: E402
from smart_gym.exercise_config import ExerciseTracker, available_exercises, load_exercise  # noqa: E402
from smart_gym.pose_estimator import PoseEstimator, VideoSource  # noqa: E402
from smart_gym.smoothing import LandmarkSmoother  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--video", required=True)
parser.add_argument("--exercise", required=True, choices=available_exercises())
parser.add_argument("--no-smoothing", action="store_true")
parser.add_argument("--csv")
args = parser.parse_args()

tracker = ExerciseTracker(load_exercise(args.exercise))
smoother = LandmarkSmoother(enabled=not args.no_smoothing)
views, curve, n, missed, start = Counter(), [], 0, 0, time.perf_counter()

with VideoSource(args.video) as video, PoseEstimator() as estimator:
    for t, frame in video:
        raw = estimator.process(t, frame)
        n, missed = n + 1, missed + (not raw.detected)
        pose = smoother(raw)
        views[view_from_yaw(body_yaw_deg(pose))] += 1
        reps = tracker.update(pose)
        for rep in reps:
            status = f"total {tracker.count}" if rep.complete else "PARTIELLE, non comptee"
            print(f"{rep.t_start:6.2f}-{rep.t_end:6.2f} s  {rep.side:5s} "
                  f"angle {rep.angle_min:5.1f} a {rep.angle_max:5.1f}  {status}")
        curve.append({"t": round(t, 3), **{k: round(v, 2) for k, v in tracker.angles.items()}})

if tracker.finish():
    print(f"derniere rep cloturee en fin de video, total {tracker.count}")
elapsed = time.perf_counter() - start
if n == 0:
    sys.exit("Aucune image lisible dans cette video.")
# Tremblement : amplitude moyenne de la derivee seconde de l'angle (plus bas = plus stable).
jitter = np.nanmean([np.nanmean(np.abs(np.diff([c[k] for c in curve], 2))) for k in tracker.angles])
print(f"\nReps : {tracker.count} | partielles : {tracker.counter.partial_count}")
print(f"Images : {n} | sans pose : {missed} | {n / elapsed:.1f} FPS | vue : {views.most_common(1)[0][0]}")
print(f"Tremblement de l'angle : {jitter:.2f} deg/image^2")
if args.csv:
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, curve[0].keys())
        writer.writeheader()
        writer.writerows(curve)
