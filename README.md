# Smart Gym Assistant

Coach sportif virtuel : à partir d'une vidéo ou d'une webcam, l'application reconnaît l'exercice (squat, pompes, curl
biceps), compte les répétitions et donne un retour sur l'exécution. Elle fonctionne sur CPU, sans entraînement.

Projet semestriel n° 4, sujet 5 « Landmark Tracking », 5ᵉ année Génie Informatique (DS), 2026/2027.
Auteurs : **Fyras Farhat** et **Ahmed Maalem**.

<img src="docs/images/apercu_squat.jpg" alt="Squat analysé : squelette, compteur, score et conseil" width="260">

*Image tirée du dataset Mendeley cité plus bas (CC BY 4.0), annotée par l'application. Visage flouté par ses auteurs.*

## Résultats sur des personnes jamais vues

30 vidéos de `data/test/`, 5 personnes absentes du réglage, évaluation lancée une fois après gel des paramètres.

| Mode | Erreur moyenne | Exact | À 1 rep près | Exercice reconnu |
|---|---|---|---|---|
| Exercice choisi | 0,63 rep | 63 % | 90 % | sans objet |
| Automatique | 0,67 rep | 70 % | 87 % | 30 / 30 |

![Comptage sur le jeu de test](results/test/comptage.png)

Vitesse : 39 images par seconde sur 2 cœurs CPU. Détails : [`results/test/rapport.md`](results/test/rapport.md).

## Installation

Python 3.11. Testé sous Windows et Linux. Depuis le dossier du projet, sous Windows :

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
```

`requirements-lock.txt` fige aussi les dépendances indirectes.

Si `DLL load failed while importing _framework_bindings` apparaît, installez le
[runtime Visual C++ de Microsoft](https://aka.ms/vs/17/release/vc_redist.x64.exe) puis redémarrez.

## Lancement

```powershell
streamlit run app.py
```

Choisissez l'exercice, chargez une vidéo, cliquez sur **Analyser**. Conseils de tournage : une seule personne, corps
entier visible, caméra fixe à 2 ou 3 m, bon éclairage, 30 images par seconde.

En ligne de commande :

```powershell
python scripts/demo.py
python scripts/demo.py --video ma_video.mp4 --exercise squat
```

## Reproduire l'évaluation

1. Télécharger `Dataset Exercise-wise.zip` sur [Mendeley Data](https://doi.org/10.17632/kgbb3yn47p.3) (voir [`data/SOURCES.md`](data/SOURCES.md)).
2. Extraire les clips, puis évaluer :

```powershell
python scripts/prepare_data.py --zip "Dataset Exercise-wise.zip"
python evaluate.py --videos data/dev/
python evaluate.py --videos data/test/
```

Pour un autre dossier, placer dedans un `annotations.csv` avec les colonnes `video,exercise,reps`.

## Structure

| Fichier | Rôle |
|---|---|
| `app.py` | Interface Streamlit |
| `evaluate.py` | Métriques, matrice de confusion, analyse des erreurs |
| `smart_gym/pose_estimator.py` | Lecture vidéo et landmarks MediaPipe |
| `smart_gym/smoothing.py` | Filtre One-Euro, landmarks peu visibles |
| `smart_gym/angles.py` | Angles, vue, mesures de posture |
| `smart_gym/rep_counter.py` | Machine à états à seuils relatifs |
| `smart_gym/exercise_recognizer.py` | Reconnaissance par règles |
| `smart_gym/form_feedback.py` | Règles de forme, score par répétition |
| `smart_gym/session.py` | Assemblage, fatigue, export CSV et JSON |
| `smart_gym/pipeline.py`, `visualizer.py` | Analyse de bout en bout, annotations sur l'image |
| `smart_gym/exercises/*.yaml` | Réglages et règles de chaque exercice |
| `scripts/` | Démo, préparation des données, comparaison de modèles |
| `tests/` | Tests automatiques |
| `docs/` | [Documentation technique](docs/DOCUMENTATION.md), [journal des expériences](docs/EXPERIENCES.md) |

## Limites

- De profil, le bras caché n'est pas compté.
- Scènes sombres, petites amplitudes et personne en partie masquée : le comptage se dégrade.
- Le score de forme repose sur des règles choisies par nous, pas sur l'avis d'un expert. Il ne remplace pas un coach.
- Une seule personne à la fois.

## Contributions

| Membre | Contributions |
|---|---|
| Les deux | Recomptage à la main de 6 clips de test |
| Fyras Farhat | Installation et tests sous Windows, essais de l'application sur des vidéos |
| Ahmed Maalem | _à compléter_ |

Le code et la documentation ont été développés avec l'assistance de Claude (Anthropic).

## Crédits et licence

- Projet dérivé de [fitness-trainer-pose-estimation](https://github.com/yakupzengin/fitness-trainer-pose-estimation) de
  Yakup Zengin, licence MIT (voir [`LICENSE`](LICENSE)). Repris : le principe de la machine à états et la description des
  exercices en YAML. Le code a été réécrit.
- Vidéos : Duddela Sai Prashanth et al., *A Multi-View Raw Video Dataset of Seven Fitness Exercises*, Mendeley Data, CC BY 4.0.
- Pose : MediaPipe (Google), licence Apache 2.0.
