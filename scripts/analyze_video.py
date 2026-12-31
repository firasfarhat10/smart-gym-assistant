"""Analyse complete d'une video : reconnaissance, reps, forme, export.

python scripts/analyze_video.py --video ma_video.mp4
python scripts/analyze_video.py --video ma_video.mp4 --exercise squat --out results/essai
python scripts/analyze_video.py --video ma_video.mp4 --exercise squat --save-video results/demo.mp4
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smart_gym.exercise_config import available_exercises  # noqa: E402
from smart_gym.pipeline import analyze  # noqa: E402
from smart_gym.session import AUTO  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--video", required=True)
parser.add_argument("--exercise", default=AUTO, choices=[AUTO, *available_exercises()])
parser.add_argument("--out", help="prefixe des fichiers exportes (defaut : results/<nom de la video>)")
parser.add_argument("--save-video", help="enregistre la video annotee (.mp4)")
args = parser.parse_args()

result = analyze(args.video, args.exercise, output=args.save_video)
session = result.session
if result.frames == 0:
    sys.exit("Aucune image lisible dans cette video.")

for r in session.records:
    label = f"rep {r.number}" if r.complete else "partielle"
    loss = f"  vitesse {-r.speed_loss:+.0f} %" if r.speed_loss is not None else ""
    print(f"{r.exercise:10s} {label:9s} {r.side:5s} {r.t_start:6.2f}-{r.t_end:6.2f} s  "
          f"{r.angle_min:.0f}-{r.angle_max:.0f} deg  {r.view:7s} score {r.score}{loss}  {r.messages}")
    if r.not_evaluated:
        print(f"{'':21s} non evaluable dans cette vue : {r.not_evaluated}")
print(f"\nExercice : {session.main_exercise} | {result.fps:.1f} FPS")
for name, s in session.summary()["exercises"].items():
    print(f"{name} : {s['reps']} reps, {s['partial_reps']} partielles, score moyen {s['mean_score']}, "
          f"fatigue a partir de la rep {s['fatigue_from_rep']}, conseils {s['main_advice']}")
prefix = args.out or Path(__file__).resolve().parents[1] / "results" / Path(args.video).stem
print("Exports :", *session.export(prefix))
