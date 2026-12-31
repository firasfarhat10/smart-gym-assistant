"""Extrait du ZIP Mendeley un petit jeu dev/test propre pour nos 3 exercices.

python scripts/prepare_data.py --zip "Dataset Exercise-wise.zip"

  * Separation PAR PERSONNE : personne n'est a la fois dans dev et dans test,
    sinon le test mesurerait la memorisation et non la generalisation.
  * Doublons : le dataset contient des fichiers identiques sous des etiquettes
    differentes ("good" ET "bad"). Toutes les copies sont ecartees.
  * Le ZIP n'est pas decompresse en entier : seuls les fichiers choisis sont lus.

Cree data/annotations.csv, ou la colonne "reps" est a remplir A LA MAIN.
"""
import argparse
import csv
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r"subject[_\- ]*(\d+)[_\- ]+(.+?)[_\- ]+(good|bad)[_\- ]+(front|side|diagonal)", re.I)
KEYWORDS = {"push": "push_up", "squat": "squat", "curl": "bicep_curl", "bicep": "bicep_curl"}
FIELDS = ["video", "split", "exercise", "view", "quality", "subject", "reps", "notes"]


def parse(path: str):
    """Chemin -> (personne, exercice, qualite, vue), ou None si hors sujet."""
    m = NAME.search(Path(path).stem)
    if not m or not path.lower().endswith(".mp4"):
        return None
    exercise = next((v for k, v in KEYWORDS.items() if k in m[2].lower()), None)
    return (int(m[1]), exercise, m[3].lower(), m[4].lower()) if exercise else None


def select(entries, n_dev, n_test, views):
    """entries : (cle parse, ZipInfo). Renvoie [(split, cle, ZipInfo)]."""
    copies = Counter((i.CRC, i.file_size) for _, i in entries)  # meme contenu = meme CRC + taille
    clean = {k: i for k, i in entries if copies[i.CRC, i.file_size] == 1}
    exercises = sorted(set(KEYWORDS.values()))

    def pick(subject, rank):
        """Un clip par exercice et par vue, en alternant bonne et mauvaise forme."""
        chosen = []
        for j, exercise in enumerate(exercises):
            order = ("good", "bad") if (rank + j) % 2 == 0 else ("bad", "good")
            quality = next((q for q in order
                            if all((subject, exercise, q, v) in clean for v in views)), None)
            if quality is None:
                return None  # personne incomplete : ignoree
            chosen += [(subject, exercise, quality, v) for v in views]
        return chosen

    result, rank = [], 0
    for subject in sorted({k[0] for k in clean}):
        if rank == n_dev + n_test:
            break
        chosen = pick(subject, rank)
        if chosen:
            split = "dev" if rank < n_dev else "test"
            result += [(split, k, clean[k]) for k in chosen]
            rank += 1
    return result, len(entries) - len(clean), rank


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--dev", type=int, default=4, help="nombre de personnes pour dev")
    parser.add_argument("--test", type=int, default=5, help="nombre de personnes pour test")
    parser.add_argument("--views", nargs="+", default=["front", "side"])
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    with zipfile.ZipFile(args.zip) as archive:
        entries = [(k, i) for i in archive.infolist() if (k := parse(i.filename))]
        if not entries:
            examples = "\n".join(archive.namelist()[:10])
            sys.exit(f"Aucun nom de fichier reconnu. Exemples dans le ZIP :\n{examples}")
        chosen, dropped, people = select(entries, args.dev, args.test, args.views)
        if people < args.dev + args.test:
            sys.exit(f"Seulement {people} personnes completes : reduisez --dev ou --test.")

        table = args.out / "annotations.csv"
        previous = {}
        if table.exists():  # on ne perd jamais une annotation deja saisie
            with open(table, newline="", encoding="utf-8-sig") as f:
                previous = {r["video"]: r for r in csv.DictReader(f)}
        rows = {}
        for split, (subject, exercise, quality, view), info in chosen:
            rel = f"{split}/{exercise}_s{subject:03d}_{quality}_{view}.mp4"
            target = args.out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with archive.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            old = previous.get(rel, {})
            rows[rel] = dict(zip(FIELDS, [rel, split, exercise, view, quality, subject,
                                          old.get("reps", ""), old.get("notes", "")]))
        rows = {**{k: v for k, v in previous.items() if k not in rows}, **rows}
        with open(table, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            writer.writerows(rows.values())

    print(f"{len(entries)} videos de nos exercices, {dropped} copies en double ecartees.")
    print("Clips extraits :", dict(Counter(s for s, *_ in chosen)))
    print(f"A faire : remplir la colonne 'reps' de {table}")


if __name__ == "__main__":
    main()
