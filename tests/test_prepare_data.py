"""Test de la preparation des donnees sur un faux ZIP."""
import csv
import subprocess
import sys
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"


def test_split_by_person_and_duplicates(tmp_path):
    archive = tmp_path / "d.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for s in range(1, 7):
            for ex in ("push_up", "squat", "bicep_curl", "tricep_extension"):
                for q in ("good", "bad"):
                    for v in ("front", "side", "diagonal"):
                        name = f"subject_{s:03d}_{ex}_{q}_{v}.mp4"
                        # personne 1 : squat "good" et "bad" identiques, donc inutilisable
                        body = f"dup{v}" if (s, ex) == (1, "squat") else name
                        z.writestr(f"D/{ex}/{q}/{v}/{name}", body)
    cmd = [sys.executable, str(SCRIPT), "--zip", str(archive), "--dev", "2", "--test", "3", "--out", str(tmp_path)]
    subprocess.run(cmd, check=True)
    table = tmp_path / "annotations.csv"
    rows = list(csv.DictReader(open(table, encoding="utf-8")))
    people = {s: {r["subject"] for r in rows if r["split"] == s} for s in ("dev", "test")}
    assert people == {"dev": {"2", "3"}, "test": {"4", "5", "6"}}
    assert len(rows) == 5 * 3 * 2 and {r["quality"] for r in rows} == {"good", "bad"}
    assert all((tmp_path / r["video"]).exists() for r in rows)
    # relancer le script conserve les annotations deja saisies
    table.write_text(table.read_text(encoding="utf-8").replace(",2,,", ",2,12,"), encoding="utf-8")
    subprocess.run(cmd, check=True)
    assert "12" in {r["reps"] for r in csv.DictReader(open(table, encoding="utf-8"))}
