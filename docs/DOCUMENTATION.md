# Documentation technique

Smart Gym Assistant, par Fyras Farhat et Ahmed Maalem. Projet semestriel n° 4, sujet 5 « Landmark Tracking ».

## 1. Problématique

Une personne qui s'entraîne seule perd le compte de ses répétitions et ne voit pas ses défauts d'exécution.
Peut-on l'aider avec une simple caméra, sans capteur, sur un ordinateur ordinaire ?

Objectifs :

1. reconnaître le squat, les pompes et le curl biceps ;
2. compter les répétitions, de face comme de profil ;
3. donner un retour compréhensible sur chaque répétition ;
4. fonctionner sur CPU, sur une personne jamais vue, sans modifier le code.

Scénarios d'utilisation : analyse d'une vidéo de téléphone après la séance, ou séance en direct devant une webcam.

## 2. Étude comparative

### Modèles de pose

| Modèle | Points | 3D | Personnes | Licence | Remarque |
|---|---|---|---|---|---|
| **MediaPipe Pose (retenu)** | 33, avec les pieds | oui | 1 | Apache 2.0 | conçu pour le temps réel sur CPU |
| YOLO11-Pose | 17 | non | plusieurs | AGPL-3.0 | dépend de PyTorch |
| MoveNet | 17 | non | 1 (6 en MultiPose) | Apache 2.0 | très rapide, sans profondeur |
| OpenPose | 25 | non | plusieurs | non commerciale | pratique surtout avec un GPU |

Nous avons mesuré MediaPipe et YOLO11n-Pose sur les 24 clips de `dev`, exercice choisi, sur le même CPU
(`scripts/compare_models.py`) :

| Modèle, même compteur | Erreur moyenne | Exact | Pose détectée | Images par seconde (pose seule) |
|---|---|---|---|---|
| **MediaPipe, avec la 3D (retenu)** | 0,50 rep | 71 % | 95,8 % | 36 |
| MediaPipe, 2D seulement | 0,88 rep | 67 % | 95,8 % | 38 |
| YOLO11n-Pose, 2D | 2,33 reps | 42 % | 99,0 % | 17 |

- La ligne « 2D seulement » sépare l'effet de la profondeur de celui du modèle : la 3D réduit l'erreur de 0,88 à 0,50.
- YOLO détecte la personne un peu plus souvent, mais compte moins bien et tourne environ deux fois moins vite.
- **Biais à connaître :** les seuils ont été choisis avec MediaPipe sur ces mêmes clips, et la visibilité n'a pas le même
  sens dans les deux modèles. YOLO ferait sans doute mieux avec ses propres réglages. Le tableau montre que MediaPipe
  convient à notre programme, pas que YOLO-Pose est un moins bon modèle.

### Méthode de reconnaissance et de comptage

| Solution | Avantage | Inconvénient |
|---|---|---|
| Réseau récurrent (Riccio, arXiv 2411.11548) | apprend des motifs complexes | entraînement, données, décisions difficiles à expliquer |
| **Règles géométriques (retenu)** | aucun entraînement, chaque décision s'explique | à écrire pour chaque exercice |

Aucun fine-tuning n'a été fait : le modèle préentraîné suffit, et trois exercices se séparent avec trois mesures lisibles.

## 3. Architecture

```mermaid
flowchart LR
    V[Vidéo ou webcam] --> P[pose_estimator<br/>33 landmarks]
    P --> L[smoothing<br/>One-Euro, visibilité]
    L --> A[angles<br/>mesures par image]
    A --> C[rep_counter<br/>machine à états]
    C -->|une rep finie| R[exercise_recognizer<br/>règles]
    R --> F[form_feedback<br/>score et conseils]
    F --> S[session<br/>historique, fatigue]
    S --> UI[app.py]
    S --> X[CSV, JSON, vidéo annotée]
```

Le reste du projet ne connaît que l'objet `PoseFrame`. Changer de modèle de pose ne touche qu'un fichier, ce que
démontre `scripts/compare_models.py`.

## 4. Choix méthodologiques

### Suivi temporel et lissage

MediaPipe détecte la personne, puis la suit d'image en image et ne relance la détection qu'en cas de perte. Son lissage
interne est coupé pour ne pas lisser deux fois. Notre filtre One-Euro (Casiez et al., CHI 2012) est un passe-bas dont la
fréquence de coupure augmente avec la vitesse : `fc = fc_min + β·|vitesse|`. Il lisse fort au repos et peu en mouvement.

Un landmark peu visible garde sa dernière position fiable pendant 0,3 s. Ensuite, sa position devinée par le modèle sert
encore à compter les mouvements symétriques, mais plus à juger la forme.

### Comptage

Une machine à deux états, tendu et fléchi, suit l'angle du genou ou du coude :

- l'angle baisse d'au moins `swing_deg` depuis son maximum : passage à fléchi ;
- l'angle remonte d'au moins `swing_deg` depuis son minimum : répétition acquise.

Ces seuils **relatifs** s'adaptent à la personne et à la caméra. Des seuils fixes échouaient (section 6).
S'y ajoutent une médiane glissante de 0,3 s, une durée minimale de phase et une durée minimale de répétition. Toutes les
durées sont en temps de la vidéo, jamais en temps de calcul.

| Exercice | Signal | `swing_deg` | Raison |
|---|---|---|---|
| Squat | genou, 3D | 25° | de face, l'angle 2D du genou est écrasé par la perspective |
| Pompes | coude, 2D | 15° | corps horizontal : la profondeur estimée est peu fiable |
| Curl | coude, 3D, un compteur par bras | 30° | les bras peuvent alterner |

Pour le curl, deux répétitions simultanées des deux bras comptent pour une.

### Reconnaissance

Sur l'intervalle de chaque répétition : mains au niveau des chevilles et genoux stables, donc pompe ; sinon genoux
visibles qui fléchissent, donc squat ; sinon coudes qui fléchissent, donc curl. Changer d'exercice exige deux répétitions
confirmées de suite.

### Retour de forme

Chaque règle compare une mesure à deux bornes et donne une qualité entre 0 et 1. Le score est la moyenne pondérée des
règles **mesurables dans la vue**. Le dos ne se juge pas de face, les genoux ne se jugent pas de profil : la règle est
alors « non évaluable » et ne coûte aucun point.

| Exercice | Règles |
|---|---|
| Squat | profondeur, dos (profil), genoux (face), tempo |
| Pompes | profondeur, hanches trop basses ou hautes (profil), extension, tempo |
| Curl | amplitude, extension, coude et élan (profil), tempo |

La vitesse de la phase d'effort est comparée à la meilleure des trois premières répétitions. Une perte d'au moins 20 %
sur deux répétitions de suite est signalée comme un signe possible de fatigue.

## 5. Données

Dataset public Mendeley (CC BY 4.0) : 26 personnes filmées au smartphone en salle. Sources et licences dans
[`data/SOURCES.md`](../data/SOURCES.md).

| Jeu | Clips | Personnes | Usage |
|---|---|---|---|
| `dev` | 24 | 4 | réglage |
| `test` | 30 | 5 autres | évaluation finale |
| Vidéos personnelles | non évaluées à ce jour | les auteurs | généralisation, jamais utilisées pour le réglage |

La séparation est faite **par personne**. Les doublons du dataset, parfois étiquetés à la fois « good » et « bad », sont
écartés. Ces étiquettes n'ont pas de définition publiée : nous ne les utilisons pas comme vérité terrain.

Le nombre de répétitions a été annoté à partir d'images, avec une assistance IA et sans utiliser notre programme. Les
auteurs ont recompté 6 clips de test ; les écarts sont publiés dans [`EXPERIENCES.md`](EXPERIENCES.md).

Confidentialité : aucune vidéo n'est publiée dans le dépôt, tout le traitement est local, les visages du dataset sont floutés.

## 6. Expérimentations

| Étape | Erreur moyenne sur `dev` | Clips exacts |
|---|---|---|
| Première version, seuils fixes | 6,00 | 6 / 24 |
| Seuils relatifs (retenue) | 0,50 | 17 / 24 |
| Retenue, sans aucun des trois filtres | 4,12 | non mesuré |

Le détail (ablation, sensibilité, résolution) est dans [`EXPERIENCES.md`](EXPERIENCES.md).

## 7. Performances

Évaluation sur `test`, paramètres figés avant le lancement.

| Mode | Erreur moyenne | Exact | À 1 rep près | Reconnaissance |
|---|---|---|---|---|
| Exercice choisi | 0,63 rep | 63 % | 90 % | sans objet |
| Automatique | 0,67 rep | 70 % | 87 % | 30 / 30 |

![Comptage](../results/test/comptage.png)

| Exercice | Face | Profil |
|---|---|---|
| Squat | 0,6 | 0,2 |
| Pompes | 1,2 | 0,4 |
| Curl | 0,0 | 1,4 |

Avec les comptages des auteurs sur les clips en désaccord, l'erreur serait de 0,60 au lieu de 0,63 : la conclusion ne change pas.

Vitesse : 39 images par seconde sur 2 cœurs CPU, plus que les 30 images par seconde d'une vidéo courante.

### Analyse des erreurs

- **Pompes de face, personne 9 : 12 au lieu de 7.** Seulement 55 % des landmarks sont fiables. Entre 8 et 13 secondes,
  l'angle du coude saute alors que les bras sont presque tendus.
- **Curl de profil, personne 11 : 13 au lieu de 9.** Scène très sombre. Une seule montée hésitante est comptée trois fois.
- **Curl de profil en général** : c'est la vue la plus difficile (1,4 rep d'erreur), avec un léger sur-comptage.
- Une personne et un clip pèsent lourd sur 5 clips par case : ces moyennes par vue sont indicatives.

## 8. Limites et améliorations

| Limite | Piste |
|---|---|
| Scènes sombres, personne masquée | refuser de compter quand trop de landmarks sont peu fiables |
| Bras caché de profil | conseiller la vue de face pour le curl |
| Angles 3D comprimés, pas anatomiques | calibration par personne |
| Bornes de forme choisies par nous | validation par un coach, données étiquetées par défaut précis |
| Vitesse non mesurable à 15 images par seconde | filmer à 30 images par seconde ou plus |
| Une seule personne | modèle multi-personnes avec suivi d'identité |

La première piste vient des erreurs observées sur `test`. Nous ne l'avons pas appliquée : corriger après avoir vu le test
le rendrait inutilisable comme mesure de généralisation.

## Références

- Bazarevsky et al., *BlazePose: On-device Real-time Body Pose Tracking*, 2020.
- Casiez, Roussel, Vogel, *1€ Filter*, CHI 2012.
- Riccio, *Real-Time Fitness Exercise Classification and Counting from Video Frames*, arXiv 2411.11548.
- Duddela Sai Prashanth et al., *A Multi-View Raw Video Dataset of Seven Fitness Exercises*, Mendeley Data, 2026.
- Zengin, *fitness-trainer-pose-estimation*, GitHub, licence MIT.
