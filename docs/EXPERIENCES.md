# Journal des expériences

Jeu utilisé : `data/dev/` (24 clips, 4 personnes, vues de face et de profil). `data/test/` n'a servi à aucun réglage.
Ces chiffres ont servi à choisir les réglages : ils ne mesurent pas la généralisation. Celle-ci est mesurée à la fin, sur `test`.

## Vérité terrain

- Les 54 clips ont été comptés par Claude (assistant IA) à partir d'images : coupes temporelles (une colonne de pixels
  empilée dans le temps) et planches d'images. Ni notre programme ni MediaPipe n'ont servi à compter.
- `dev` : compté avant le premier lancement du programme sur ces clips.
- `test` : compté le 30/12/2026, avant tout lancement du programme sur ces clips. Réglages déjà figés à cette date.
- Une répétition est un cycle complet. Une répétition coupée au début ou à la fin ne compte pas.
- Curl alterné : chaque bras compte pour une répétition. De profil, on ne compte que le bras visible,
  car l'autre est caché par le corps. Le total des deux bras est dans `notes`.

### Vérifications

| Qui | Quand | Clips | Résultat |
|---|---|---|---|
| Claude (IA), 2e passage | 30/12/2026 | `dev` : `bicep_curl_s004_bad_side`, `bicep_curl_s002_bad_side`, `squat_s001_good_side`, `squat_s002_bad_side`, `squat_s003_good_side`, `push_up_s003_bad_side` | 6 / 6 confirmés |
| Fyras Farhat et Ahmed Maalem | 30/12/2026 | 6 clips de `test` (détail ci-dessous) | 2 accords sur 6 au premier comptage |

Le 2e passage est fait par la même IA, après avoir vu les résultats du programme sur `dev` : ce n'est pas un contrôle
indépendant. Celui des étudiants l'est. Il a eu lieu avant tout lancement du programme sur `test`.

| Clip de `test` | IA | Étudiants | Explication probable de l'écart | Valeur retenue |
|---|---|---|---|---|
| `squat_s011_good_side` | 13 | 14 | la 1re descente a commencé avant le début du clip | 13 |
| `push_up_s009_bad_side` | 7 | 6 | une flexion peu visible à 0,6 s | 7 |
| `squat_s008_bad_side` | 22 | 22 | accord | 22 |
| `bicep_curl_s007_good_front` | 10 | 3 à deux bras + 4 alternances | la 8e rep alternée est coupée par la fin du clip | 10 |
| `bicep_curl_s008_bad_front` | 25 | 26 | erreur probable de comptage, clip rapide | 25 |
| `push_up_s011_bad_front` | 6 | 6 | accord | 6 |

Les valeurs de l'annotation initiale sont conservées, car elles suivent la même règle sur les 54 clips. Le choix a été fait
avant le lancement sur `test`. Les explications ci-dessus viennent de l'IA et n'ont pas été confirmées par les étudiants.
Le résultat obtenu avec leurs comptages est donc publié lui aussi, dans la section « Évaluation finale ».

## Comptage (exercice choisi à la main)

| Version | Erreur moyenne (reps) | Clips exacts |
|---|---|---|
| V1 : seuils fixes en degrés | 6,00 | 6 / 24 |
| V2 : seuils relatifs (version retenue) | 0,50 | 17 / 24 |

Cause de l'échec de V1 : l'angle mesuré en position tendue ou fléchie varie beaucoup selon la personne et la caméra.
V1 avait pourtant un comptage exact sur trois vidéos de curl : trois vidéos ne suffisent pas pour valider un seuil.

## Apport de chaque filtre (V2)

| Configuration | Erreur moyenne |
|---|---|
| Complète | 0,50 |
| Sans One-Euro | 0,46 |
| Sans médiane glissante | 0,42 |
| Sans durée minimale de phase | 0,46 |
| Sans les trois | 4,12 |

Pris un par un, les filtres sont redondants pour le comptage : en retirer un ne change presque rien. Les retirer tous
le fait échouer. Le One-Euro reste utile pour stabiliser le squelette et les angles affichés.

## Sensibilité au réglage principal (`swing_deg`)

| Exercice | Valeurs essayées | Erreur moyenne |
|---|---|---|
| Squat | 18 / 20 / 22 / **25** / 28 | 0,67 / 0,54 / 0,54 / **0,54** / 0,54 |
| Pompes | 12 / **15** / 18 / 20 | 0,54 / **0,54** / 0,62 / 0,67 |
| Curl | 25 / **30** / 35 / 40 | 0,67 / **0,54** / 0,50 / 0,58 |

Mesuré avant le dernier réglage des répétitions partielles (0,54 puis 0,50). L'erreur est stable autour des valeurs retenues.

## Reconnaissance automatique

22 clips sur 24, erreur moyenne de comptage de 0,71. Les deux échecs sont des curls de profil où la pose est mauvaise
(scène sombre, jambes mal détectées).

Mesure retenue : la hauteur des mains au-dessus des chevilles (environ 0 m en pompe, plus de 0,6 m en curl).
L'inclinaison du torse, essayée d'abord, échoue sur les pompes de face.

## Limites observées

- Squat de profil dans une scène sombre : 15 reps sur 18 et 6 sur 8.
- Les visages du dataset sont floutés. Le détecteur de MediaPipe s'appuie en partie sur le visage : c'est une explication
  possible des pertes de pose, non vérifiée.
- De profil, le bras caché n'est pas compté.
- Forme : les bornes viennent des distributions observées sur `dev`, pas d'un expert. Les étiquettes good/bad du dataset
  ne sont pas définies et ne permettent pas de valider le score.
- Vitesse et fatigue : non mesurables à 15 images par seconde (trop peu d'images par montée). Il faut une vidéo à 30.

## Sensibilité à la résolution

Réduire les images à 1280 px avant MediaPipe fait passer l'erreur sur `dev` de 0,50 à 0,71 (exercice choisi), et la
reconnaissance de 22 à 24 clips sur 24. Une perturbation minime déplace donc le résultat d'environ 0,2 rep : les écarts
de cet ordre entre deux versions ne sont pas significatifs sur 24 clips. Choix retenu : ne réduire que les vidéos
au-delà de 1080p.

## Comparaison des modèles de pose

`python scripts/compare_models.py`, 24 clips de `dev`, exercice choisi. Seul le modèle de pose change.

| Modèle, même compteur | Erreur moyenne | Exact | Pose détectée | Images par seconde (pose seule) |
|---|---|---|---|---|
| **MediaPipe, avec la 3D (retenu)** | 0,50 rep | 71 % | 95,8 % | 36 |
| MediaPipe, 2D seulement | 0,88 rep | 67 % | 95,8 % | 38 |
| YOLO11n-Pose, 2D | 2,33 reps | 42 % | 99,0 % | 17 |

Erreur par exercice :

| Modèle | Squat | Pompes | Curl |
|---|---|---|---|
| MediaPipe, avec la 3D | 0,75 | 0,00 | 0,75 |
| MediaPipe, 2D seulement | 1,25 | 0,00 | 1,38 |
| YOLO11n-Pose, 2D | 3,00 | 0,75 | 3,25 |

Les réglages ont été choisis avec MediaPipe sur ces mêmes clips : la comparaison l'avantage. YOLO n'a pas été réglé à part.

## Évaluation finale sur `test`

30 clips, 5 personnes absentes de `dev`. Lancée une fois, le 30/12/2026, après gel des réglages. Rien n'a été modifié ensuite.

| Vérité terrain | Mode | Erreur moyenne | Exact |
|---|---|---|---|
| Annotation initiale (résultat principal) | exercice choisi | 0,63 | 19 / 30 |
| Annotation initiale (résultat principal) | automatique | 0,67 | 21 / 30 |
| Comptages des étudiants sur 3 clips en désaccord | exercice choisi | 0,60 | 20 / 30 |
| Comptages des étudiants sur 3 clips en désaccord | automatique | 0,63 | 22 / 30 |

Le 4e clip en désaccord (`bicep_curl_s007_good_front`) reste à 10 dans les deux cas : « 3 à deux bras et 4 alternances » ne
donne pas un total comparable. Analyse des erreurs : [`DOCUMENTATION.md`](DOCUMENTATION.md) et `results/test/rapport.md`.
