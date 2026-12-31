"""Evaluation quantitative sur un dossier de videos annotees.

python evaluate.py --videos data/dev/
python evaluate.py --videos data/test/
python evaluate.py --videos mon_dossier/ --annotations mon_dossier/annotations.csv

Verite terrain : CSV avec au moins les colonnes video, exercise, reps.
Chaque video est evaluee deux fois a partir des memes poses :
  * manuel : l'exercice est donne (configuration initiale autorisee par le sujet) ;
  * auto   : l'exercice doit etre reconnu.
Aucun reglage n'est modifie ici. Resultats dans results/<nom du dossier>/.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from smart_gym.exercise_config import available_exercises, load_exercise
from smart_gym.exercise_recognizer import UNKNOWN
from smart_gym.pipeline import read_poses, replay
from smart_gym.session import AUTO
from smart_gym.smoothing import LandmarkSmoother

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def load_annotations(path: Path) -> dict[str, dict]:
    """Nom de fichier -> ligne. Refuse les lignes incompletes plutot que d'inventer."""
    rows = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["reps"].strip() and row["exercise"] in available_exercises():
                rows[Path(row["video"]).name] = {**row, "reps": int(row["reps"])}
    return rows


def reliability(poses) -> float:
    """Part des landmarks du corps juges fiables : explique beaucoup d'erreurs."""
    smoother = LandmarkSmoother()
    return float(np.mean([smoother(p).reliable[11:29].mean() for p in poses]))


def count_metrics(rows: list[dict], key: str) -> dict:
    error = np.array([r[key] - r["reps"] for r in rows])
    truth = np.array([r["reps"] for r in rows])
    return {"videos": len(rows), "mae": round(float(np.abs(error).mean()), 2),
            "biais": round(float(error.mean()), 2),
            "exact_pct": round(100 * float((error == 0).mean()), 1),
            "a_1_pres_pct": round(100 * float((np.abs(error) <= 1).mean()), 1),
            "erreur_relative_pct": round(100 * float(np.abs(error).sum() / max(truth.sum(), 1)), 1)}


def confusion(rows: list[dict]) -> tuple[list[str], np.ndarray]:
    names = available_exercises() + [UNKNOWN]
    matrix = np.zeros((len(names), len(names)), int)
    for r in rows:
        matrix[names.index(r["exercise"]), names.index(r["recognized"])] += 1
    return names, matrix


def label(name: str) -> str:
    return "Inconnu" if name == UNKNOWN else load_exercise(name).label


def plot(rows: list[dict], out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ink, soft, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft,
                         "ytick.color": soft, "axes.edgecolor": "#c2c2c2", "axes.titlecolor": ink})

    # 1. Compte / verite, un panneau par exercice, meme echelle
    names = [n for n in available_exercises() if any(r["exercise"] == n for r in rows)]
    top = max(max(r["reps"], r["pred_manual"]) for r in rows) + 2
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.9), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        sub = [r for r in rows if r["exercise"] == name]
        ax.plot([0, top], [0, top], color="#c2c2c2", lw=1, zorder=1)
        ax.scatter([r["reps"] for r in sub], [r["pred_manual"] for r in sub], s=60, color="#257de0",
                   edgecolor="white", linewidth=1.5, zorder=3)
        for r in sub:
            if abs(r["pred_manual"] - r["reps"]) >= 2:
                ax.annotate(f"{r['pred_manual'] - r['reps']:+d}", (r["reps"], r["pred_manual"]),
                            xytext=(7, -3), textcoords="offset points", fontsize=9, color=ink)
        ax.set(title=label(name), xlabel="Répétitions réelles", xlim=(0, top), ylim=(0, top))
        ax.set_xticks(range(0, top + 1, 5))
        ax.set_yticks(range(0, top + 1, 5))
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Répétitions comptées")
    fig.suptitle(f"Comptage, {title} (sur la diagonale : exact)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "comptage.png", dpi=150)
    plt.close(fig)

    # 2. Matrice de confusion : une seule teinte, du clair au fonce
    names, matrix = confusion(rows)
    shown = [i for i, n in enumerate(names) if n != UNKNOWN and matrix[i].sum()]
    data = matrix[shown]
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    ax.imshow(data, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", "#1757ac"]), vmin=0)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, data[i, j], ha="center", va="center", fontsize=13,
                    color="white" if data[i, j] > 0.6 * data.max() else ink)
    ax.set_xticks(range(len(names)), [label(n) for n in names])
    ax.set_yticks(range(len(shown)), [label(names[i]) for i in shown])
    ax.set(xlabel="Exercice reconnu", ylabel="Exercice réel")
    ax.set_title(f"Reconnaissance, {title}", fontsize=12)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=150)
    plt.close(fig)


def report(rows: list[dict], summary: dict, title: str) -> str:
    line = lambda name, m: (f"| {name} | {m['videos']} | {m['mae']} | {m['exact_pct']} % | "
                            f"{m['a_1_pres_pct']} % | {m['biais']:+} |")
    head = ["| | Vidéos | Erreur moyenne (reps) | Exact | À 1 rep près | Biais |", "|---|---|---|---|---|---|"]
    text = [f"# Évaluation : {title}", "", f"{len(rows)} vidéos annotées. Vitesse moyenne : "
            f"{summary['fps_mean']} FPS (pose et analyse, CPU).", "", "## Comptage", "", *head,
            line("Exercice choisi", summary["manual"]), line("Exercice reconnu automatiquement", summary["auto"]),
            "", "### Détail (exercice choisi)", "", *head]
    text += [line(k, m) for k, m in summary["by_group"].items()]
    names, matrix = confusion(rows)
    text += ["", "## Reconnaissance de l'exercice", "",
             f"Exactitude : {summary['recognition_accuracy_pct']} %", "",
             "| Réel \\ Reconnu | " + " | ".join(label(n) for n in names) + " |", "|---" * (len(names) + 1) + "|"]
    text += [f"| {label(n)} | " + " | ".join(map(str, matrix[i])) + " |"
             for i, n in enumerate(names) if matrix[i].sum()]
    wrong = sorted((r for r in rows if r["pred_manual"] != r["reps"] or r["recognized"] != r["exercise"]),
                   key=lambda r: -abs(r["pred_manual"] - r["reps"]))
    text += ["", "## Analyse des erreurs", "",
             "« Landmarks fiables » : part des points du corps que MediaPipe juge visibles.", "",
             "| Vidéo | Réel | Choisi | Auto | Reconnu | Vue | Landmarks fiables | Notes |", "|---|---|---|---|---|---|---|---|"]
    text += [f"| {r['video']} | {r['reps']} | {r['pred_manual']} | {r['pred_auto']} | {label(r['recognized'])} | "
             f"{r['view']} | {r['reliable_pct']} % | {r['notes']} |" for r in wrong] or ["Aucune erreur."]
    ok = [r["reliable_pct"] for r in rows if r["pred_manual"] == r["reps"]]
    ko = [r["reliable_pct"] for r in rows if r["pred_manual"] != r["reps"]]
    if ok and ko:
        text += ["", f"Landmarks fiables en moyenne : {np.mean(ok):.0f} % sur les vidéos exactes, "
                     f"{np.mean(ko):.0f} % sur les autres."]
    return "\n".join(text) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--videos", type=Path, required=True, help="dossier de videos")
    parser.add_argument("--annotations", type=Path,
                        help="CSV de verite terrain (defaut : dans le dossier, sinon data/annotations.csv)")
    parser.add_argument("--out", type=Path, help="defaut : results/<nom du dossier>")
    args = parser.parse_args()

    local = args.videos / "annotations.csv"
    truth_path = args.annotations or (local if local.exists() else ROOT / "data" / "annotations.csv")
    if not args.videos.is_dir() or not truth_path.exists():
        sys.exit(f"Introuvable : {args.videos if not args.videos.is_dir() else truth_path}")
    truth = load_annotations(truth_path)
    videos = sorted(p for p in args.videos.iterdir() if p.suffix.lower() in EXTENSIONS)
    for p in [p for p in videos if p.name not in truth]:
        print(f"IGNOREE (pas d'annotation complete) : {p.name}")
    videos = [p for p in videos if p.name in truth]
    if not videos:
        sys.exit("Aucune video annotee dans ce dossier.")

    rows = []
    for i, path in enumerate(videos, 1):
        t = truth[path.name]
        poses, pose_s = read_poses(path)
        if not poses:
            print(f"IGNOREE (illisible) : {path.name}")
            continue
        manual, manual_s = replay(poses, t["exercise"])
        auto, _ = replay(poses, AUTO)
        scores = [r.score for r in manual.records if r.score is not None]
        rows.append({"video": path.name, "exercise": t["exercise"], "view": t.get("view") or "?",
                     "reps": t["reps"], "pred_manual": manual.count(t["exercise"]),
                     "pred_auto": auto.count(t["exercise"]), "recognized": auto.main_exercise,
                     "partial": sum(not r.complete for r in manual.records),
                     "mean_score": round(float(np.mean(scores)), 1) if scores else "",
                     "reliable_pct": round(100 * reliability(poses)),
                     "fps": round(len(poses) / (pose_s + manual_s), 1), "notes": t.get("notes") or ""})
        r = rows[-1]
        print(f"[{i}/{len(videos)}] {r['video']:34s} reel {r['reps']:3d} | choisi {r['pred_manual']:3d} | "
              f"auto {r['pred_auto']:3d} ({r['recognized']}) | {r['fps']} FPS")

    groups = defaultdict(list)
    for r in rows:
        groups[f"{label(r['exercise'])}, {r['view']}"].append(r)
    summary = {"videos": len(rows), "manual": count_metrics(rows, "pred_manual"),
               "auto": count_metrics(rows, "pred_auto"),
               "by_group": {k: count_metrics(v, "pred_manual") for k, v in sorted(groups.items())},
               "recognition_accuracy_pct": round(100 * float(np.mean([r["recognized"] == r["exercise"] for r in rows])), 1),
               "fps_mean": round(float(np.mean([r["fps"] for r in rows])), 1)}

    name = args.videos.resolve().name
    out = args.out or ROOT / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "videos.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out / "resume.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "rapport.md").write_text(report(rows, summary, name), encoding="utf-8")
    plot(rows, out, name)
    print(f"\nChoisi : {summary['manual']}\nAuto   : {summary['auto']}")
    print(f"Reconnaissance : {summary['recognition_accuracy_pct']} % | {summary['fps_mean']} FPS\nResultats : {out}")


if __name__ == "__main__":
    main()
