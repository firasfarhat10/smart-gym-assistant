"""Interface Streamlit : streamlit run app.py"""
from __future__ import annotations

# A GARDER EN PREMIER. Sous Windows, pandas charge pyarrow, qui contient une ancienne
# bibliotheque Microsoft (msvcp140.dll). MediaPipe, charge apres, l'utiliserait et echouerait
# ("DLL load failed while importing _framework_bindings").
import mediapipe  # noqa: F401  isort: skip

import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from smart_gym.exercise_config import available_exercises, load_exercise
from smart_gym.pipeline import Analysis, analyze
from smart_gym.session import AUTO, WorkoutSession

VIEWS = {"front": "face", "side": "profil", "oblique": "oblique", "unknown": "inconnue"}
SIDES = {"both": "les deux", "left": "gauche", "right": "droite"}
COLUMNS = {"number": "Rep", "exercise": "Exercice", "side": "Côté", "t_start": "Début (s)", "t_end": "Fin (s)",
           "duration": "Durée (s)", "angle_min": "Angle min", "angle_max": "Angle max", "view": "Vue",
           "score": "Score", "speed_loss": "Perte de vitesse (%)", "messages": "Conseils",
           "not_evaluated": "Non évaluable"}


def label(name: str) -> str:
    if name == AUTO:
        return "Reconnaissance automatique"
    return load_exercise(name).label if name in available_exercises() else "Non reconnu"


def run(source, exercise: str, smoothing: bool, seconds: float | None = None) -> None:
    """Analyse une video, ou la webcam si seconds est donne, avec affichage en direct."""
    webcam = seconds is not None
    folder = Path(tempfile.mkdtemp(prefix="smart_gym_"))
    bar, image = st.progress(0.0, "Analyse en cours..."), st.empty()
    end = time.monotonic() + (seconds or 0)

    def on_frame(i, total, frame, session):
        if i % 3 == 0:  # une image sur 3 : le navigateur ne suit pas plus
            image.image(frame, channels="BGR", width=480 if frame.shape[0] > frame.shape[1] else 800)
            left = max(0.0, end - time.monotonic())
            done = 1 - left / seconds if webcam else i / total if total else 0.0
            bar.progress(min(max(done, 0.0), 1.0), f"Analyse en cours... {session.count()} reps")
        return time.monotonic() < end if webcam else True

    # Garde des le depart : si l'utilisateur clique sur Arreter, rien n'est perdu.
    result = Analysis(WorkoutSession(exercise, smoothing))
    st.session_state.update(live=result, folder=folder)
    try:
        analyze(source, exercise, smoothing, None if webcam else folder / "annotee.mp4", on_frame, result)
    except IOError:
        st.session_state.pop("live")
        st.error("Webcam introuvable. Vérifiez qu'elle est branchée et libre." if webcam
                 else "Impossible de lire cette vidéo.")
        return
    finally:
        bar.empty()
        image.empty()
    keep_result()
    if "result" not in st.session_state:
        st.error("Aucune image lisible.")


def keep_result() -> None:
    """Range l'analyse terminee, ou interrompue par un clic."""
    live = st.session_state.pop("live", None)
    if live is not None and live.frames:
        live.session.finish()
        st.session_state.result = live


def show(result: Analysis, folder: Path) -> None:
    session, summary = result.session, result.session.summary()
    name = session.main_exercise if session.mode == AUTO else session.mode
    stats = summary["exercises"].get(name)
    if stats is None:
        st.warning("Aucune répétition détectée. Vérifiez que le corps entier est visible, "
                   "que la scène est éclairée et que l'exercice choisi est le bon.")
    else:
        cols = st.columns(4)
        cols[0].metric("Exercice", label(name))
        cols[1].metric("Répétitions", stats["reps"])
        cols[2].metric("Score moyen", "–" if stats["mean_score"] is None else f"{stats['mean_score']:.0f}/100")
        cols[3].metric("Durée moyenne", "–" if stats["mean_duration_s"] is None else f"{stats['mean_duration_s']:.1f} s")
        if stats["partial_reps"]:
            st.info(f"{stats['partial_reps']} répétition(s) partielle(s), non comptée(s).")
        if stats["fatigue_from_rep"]:
            st.info(f"Vitesse en baisse d'au moins 20 % à partir de la rep {stats['fatigue_from_rep']} "
                    "(deux reps de suite) : signe possible de fatigue.")
        for advice in stats["main_advice"]:
            st.write(f"**À corriger :** {advice}")
        others = {k: v["reps"] for k, v in summary["exercises"].items() if k != name and v["reps"]}
        if others:
            st.write("Autres exercices détectés : " + ", ".join(f"{label(k)} ({n})" for k, n in others.items()))

    video = folder / "annotee.mp4"
    if video.exists():
        st.subheader("Vidéo annotée")
        columns = st.columns([2, 3]) if result.portrait else [st.container()]
        columns[0].video(video.read_bytes())
        columns[0].caption("Bleu : point fiable. Gris : point caché, position estimée par le modèle.")

    if session.records:
        st.subheader("Détail des répétitions")
        table = pd.DataFrame([r.__dict__ for r in session.records])
        table["exercise"] = table["exercise"].map(label)
        table["view"], table["side"] = table["view"].map(VIEWS), table["side"].map(SIDES)
        table["number"] = table["number"].map(lambda n: "partielle" if pd.isna(n) else str(int(n)))
        st.dataframe(table[list(COLUMNS)].rename(columns=COLUMNS), hide_index=True, use_container_width=True)

    curve = pd.DataFrame(result.curve)
    if len(curve) and name in available_exercises():
        curve = curve[curve["exercise"] == name].set_index("t")
        curve = curve[[c for c in SIDES if c in curve]].dropna(axis=1, how="all").rename(columns=SIDES)
        if len(curve.columns):
            st.subheader(f"Angle du {'genou' if 'knee' in load_exercise(name).joints else 'coude'}")
            st.line_chart(curve, x_label="Temps (s)", y_label="Degrés",
                          color=["#257de0", "#f47230"][:len(curve.columns)])

    reps, resume = session.export(folder / "seance")
    cols = st.columns(3)
    cols[0].download_button("Répétitions (CSV)", reps.read_bytes(), "repetitions.csv", "text/csv")
    cols[1].download_button("Résumé (JSON)", resume.read_bytes(), "seance.json", "application/json")
    if video.exists():
        cols[2].download_button("Vidéo annotée (MP4)", video.read_bytes(), "video_annotee.mp4", "video/mp4")
    detected = summary["frames_with_pose"] / max(summary["frames"], 1)
    st.caption(f"{result.frames} images, {result.fps:.0f} FPS, personne détectée sur {detected:.0%} des images.")


st.set_page_config(page_title="Smart Gym Assistant", layout="wide")
st.title("Smart Gym Assistant")
keep_result()

with st.sidebar:
    source = st.radio("Source", ["Vidéo", "Webcam"], horizontal=True)
    exercise = st.selectbox("Exercice", [*available_exercises(), AUTO], format_func=label,
                            index=available_exercises().index("squat"),
                            help="Choisir l'exercice est plus fiable que la reconnaissance automatique.")
    smoothing = st.toggle("Lissage des landmarks (One-Euro)", value=True)
    st.markdown("**Pour un bon résultat**\n- une seule personne, corps entier visible\n"
                "- caméra fixe, à 2 ou 3 m\n- scène bien éclairée\n- de face ou de profil")

if source == "Vidéo":
    upload = st.file_uploader("Vidéo à analyser", type=["mp4", "mov", "avi", "mkv", "webm", "m4v"])
    if upload and st.button("Analyser", type="primary"):
        st.session_state.pop("result", None)
        path = Path(tempfile.mkdtemp(prefix="smart_gym_")) / f"source{Path(upload.name).suffix}"
        path.write_bytes(upload.getbuffer())
        run(str(path), exercise, smoothing)
else:
    st.write("La webcam doit être branchée sur l'ordinateur qui exécute l'application.")
    seconds = st.slider("Durée de la séance (s)", 10, 180, 60, 10)
    if st.button("Démarrer", type="primary"):
        st.session_state.pop("result", None)
        st.button("Arrêter")  # un clic relance le script : la capture s'arrete, keep_result garde tout
        run(0, exercise, smoothing, seconds)

if "result" in st.session_state:
    show(st.session_state.result, st.session_state.folder)
