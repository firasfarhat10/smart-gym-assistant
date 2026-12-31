"""Demonstration : analyse une ou plusieurs videos et enregistre les versions annotees.

python scripts/demo.py                                     un clip de data/dev/ par exercice
python scripts/demo.py --video ma_video.mp4 --exercise squat
Resultats dans results/demo/ : video annotee, repetitions (CSV) et resume (JSON).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smart_gym.exercise_config import available_exercises, load_exercise  # noqa: E402
from smart_gym.pipeline import analyze  # noqa: E402
from smart_gym.session import AUTO  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--video", type=Path)
parser.add_argument("--exercise", default=AUTO, choices=[AUTO, *available_exercises()])
args = parser.parse_args()

if args.video:
    jobs = [(args.video, args.exercise)]
else:
    jobs = [(next(iter(sorted((ROOT / "data" / "dev").glob(f"{name}_*front*.mp4"))), None), name)
            for name in available_exercises()]
    if not all(path for path, _ in jobs):
        sys.exit("Aucun clip dans data/dev/ : lancez scripts/prepare_data.py, ou utilisez --video.")

for path, exercise in jobs:
    prefix = ROOT / "results" / "demo" / path.stem
    print(f"\n{path.name} : analyse en cours...")
    result = analyze(str(path), exercise, output=prefix.with_suffix(".mp4"))
    if result.frames == 0:
        print("  Aucune image lisible.")
        continue
    result.session.export(prefix)
    name = result.session.main_exercise if exercise == AUTO else exercise
    stats = result.session.summary()["exercises"].get(name)
    if stats is None:
        print("  Aucune repetition detectee.")
        continue
    print(f"  {load_exercise(name).label} : {stats['reps']} reps, score moyen {stats['mean_score']}/100, "
          f"{result.fps:.0f} FPS")
    for advice in stats["main_advice"]:
        print(f"  Conseil : {advice}")
    print(f"  Video annotee : {prefix.with_suffix('.mp4')}")
