"""Etude comparative : MediaPipe Pose et YOLO-Pose, avec le meme compteur.

pip install ultralytics==8.4.267        (optionnel, seulement pour cette etude)
python scripts/compare_models.py --videos data/dev/ --models mediapipe-3d mediapipe-2d yolo11n-pose.pt

Seul le modele de pose change. YOLO-Pose ne donne que des points 2D : la ligne
"mediapipe-2d" (memes landmarks, sans la profondeur) separe donc l'effet du modele
de l'effet de la 3D. Les reglages ont ete choisis avec MediaPipe : cela l'avantage.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import EXTENSIONS, count_metrics, load_annotations  # noqa: E402
from smart_gym.pipeline import replay  # noqa: E402
from smart_gym.pose_estimator import LANDMARKS, N_LANDMARKS, PoseEstimator, PoseFrame, VideoSource  # noqa: E402

# Index COCO (17 points) -> nom de landmark
COCO = {0: "nose", 5: "left_shoulder", 6: "right_shoulder", 7: "left_elbow", 8: "right_elbow",
        9: "left_wrist", 10: "right_wrist", 11: "left_hip", 12: "right_hip", 13: "left_knee",
        14: "right_knee", 15: "left_ankle", 16: "right_ankle"}


def flat(pose: PoseFrame) -> PoseFrame:
    """Remplace les landmarks 3D par les points 2D, a l'echelle d'un torse de 0,5 m."""
    if not np.isfinite(pose.image).any():
        return PoseFrame.empty(pose.t)
    torso = np.nanmean([np.linalg.norm(pose.image[LANDMARKS[f"{s}_shoulder"]] - pose.image[LANDMARKS[f"{s}_hip"]])
                        for s in ("left", "right")])
    world = np.column_stack([pose.image, np.zeros(N_LANDMARKS)]) * 0.5 / max(torso, 1e-6)
    return PoseFrame(pose.t, pose.image, world, pose.visibility)


class YoloEstimator:
    def __init__(self, weights: str):
        from ultralytics import YOLO
        self.model, self.last = YOLO(weights), None

    def process(self, t: float, frame: np.ndarray) -> PoseFrame:
        result = self.model.predict(frame, verbose=False, device="cpu")[0]
        if result.keypoints is None or len(result.boxes) == 0:
            return PoseFrame.empty(t)
        # Plusieurs personnes : la plus grande, puis celle la plus proche de la precedente.
        boxes = result.boxes.xywh.cpu().numpy()
        area = boxes[:, 2] * boxes[:, 3]
        if self.last is None:
            i = int(area.argmax())
        else:
            i = int((np.linalg.norm(boxes[:, :2] - self.last, axis=1) / np.sqrt(area)).argmin())
        self.last = boxes[i, :2]
        points = result.keypoints.xy[i].cpu().numpy()
        conf = result.keypoints.conf[i].cpu().numpy()
        image, visibility = np.full((N_LANDMARKS, 2), np.nan), np.zeros(N_LANDMARKS)
        for k, name in COCO.items():
            if points[k].any():
                image[LANDMARKS[name]], visibility[LANDMARKS[name]] = points[k], conf[k]
        return flat(PoseFrame(t, image, image, visibility))

    def close(self) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--videos", type=Path, default=ROOT / "data" / "dev")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data" / "annotations.csv")
    parser.add_argument("--models", nargs="+", default=["mediapipe-3d", "mediapipe-2d", "yolo11n-pose.pt"])
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "comparaison_modeles.csv")
    args = parser.parse_args()
    truth = load_annotations(args.annotations)
    videos = sorted(p for p in args.videos.iterdir() if p.suffix.lower() in EXTENSIONS and p.name in truth)

    table = []
    for model in args.models:
        rows, frames, seconds, detected = [], 0, 0.0, 0
        for path in videos:
            estimator = PoseEstimator() if model.startswith("mediapipe") else YoloEstimator(model)
            poses = []
            with VideoSource(str(path)) as video:
                for t, frame in video:
                    start = time.perf_counter()
                    pose = estimator.process(t, frame)
                    seconds += time.perf_counter() - start
                    poses.append(flat(pose) if model == "mediapipe-2d" else pose)
            estimator.close()
            exercise = truth[path.name]["exercise"]
            session, _ = replay(poses, exercise)
            frames, detected = frames + len(poses), detected + sum(p.detected for p in poses)
            rows.append({"exercise": exercise, "reps": truth[path.name]["reps"], "pred": session.count(exercise)})
            print(f"{model:18s} {path.name:34s} {rows[-1]['pred']:3d} / {rows[-1]['reps']:3d}", flush=True)
        m = count_metrics(rows, "pred")
        line = {"modele": model, "videos": m["videos"], "erreur_moyenne": m["mae"], "exact_pct": m["exact_pct"],
                "a_1_pres_pct": m["a_1_pres_pct"], "pose_detectee_pct": round(100 * detected / frames, 1),
                "fps_pose": round(frames / seconds, 1)}
        for ex in sorted({r["exercise"] for r in rows}):
            line[f"erreur_{ex}"] = count_metrics([r for r in rows if r["exercise"] == ex], "pred")["mae"]
        table.append(line)
        print(line, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, table[0])
        writer.writeheader()
        writer.writerows(table)
    print("Resultats :", args.out)


if __name__ == "__main__":
    main()
