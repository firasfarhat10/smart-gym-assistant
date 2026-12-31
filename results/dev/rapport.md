# Évaluation : dev

24 vidéos annotées. Vitesse moyenne : 39.3 FPS (pose et analyse, CPU).

## Comptage

| | Vidéos | Erreur moyenne (reps) | Exact | À 1 rep près | Biais |
|---|---|---|---|---|---|
| Exercice choisi | 24 | 0.5 | 70.8 % | 83.3 % | -0.08 |
| Exercice reconnu automatiquement | 24 | 0.71 | 70.8 % | 83.3 % | -0.46 |

### Détail (exercice choisi)

| | Vidéos | Erreur moyenne (reps) | Exact | À 1 rep près | Biais |
|---|---|---|---|---|---|
| Curl biceps, front | 4 | 0.75 | 50.0 % | 75.0 % | +0.25 |
| Curl biceps, side | 4 | 0.75 | 50.0 % | 75.0 % | +0.25 |
| Pompes, front | 4 | 0.0 | 100.0 % | 100.0 % | +0.0 |
| Pompes, side | 4 | 0.0 | 100.0 % | 100.0 % | +0.0 |
| Squat, front | 4 | 0.25 | 75.0 % | 100.0 % | +0.25 |
| Squat, side | 4 | 1.25 | 50.0 % | 50.0 % | -1.25 |

## Reconnaissance de l'exercice

Exactitude : 91.7 %

| Réel \ Reconnu | Curl biceps | Pompes | Squat | Inconnu |
|---|---|---|---|---|
| Curl biceps | 6 | 1 | 1 | 0 |
| Pompes | 0 | 8 | 0 | 0 |
| Squat | 0 | 0 | 8 | 0 |

## Analyse des erreurs

« Landmarks fiables » : part des points du corps que MediaPipe juge visibles.

| Vidéo | Réel | Choisi | Auto | Reconnu | Vue | Landmarks fiables | Notes |
|---|---|---|---|---|---|---|---|
| squat_s001_good_side.mp4 | 18 | 15 | 15 | Squat | side | 74 % | derniere rep finie sur la derniere image ; compte par IA ; recompte par IA |
| bicep_curl_s003_good_front.mp4 | 12 | 14 | 14 | Curl biceps | front | 100 % | derniere rep coupee ; compte par IA |
| bicep_curl_s003_good_side.mp4 | 6 | 8 | 6 | Curl biceps | side | 77 % | bras visible seulement ; total 2 bras = 12 ; commence bras leve ; compte par IA |
| squat_s002_bad_side.mp4 | 8 | 6 | 6 | Squat | side | 77 % | derniere remontee coupee ; compte par IA ; recompte par IA |
| bicep_curl_s001_good_front.mp4 | 15 | 14 | 14 | Curl biceps | front | 100 % | derniere rep coupee ; compte par IA |
| bicep_curl_s001_good_side.mp4 | 8 | 7 | 1 | Squat | side | 71 % | bras visible seulement ; total 2 bras = 15 ; derniere rep coupee ; compte par IA |
| squat_s002_bad_front.mp4 | 9 | 10 | 10 | Squat | front | 100 % | derniere rep finie sur la derniere image ; compte par IA |
| bicep_curl_s002_bad_side.mp4 | 5 | 5 | 5 | Pompes | side | 79 % | bras visible seulement ; total 2 bras = 11 ; premiere et derniere reps coupees ; compte par IA ; recompte par IA |

Landmarks fiables en moyenne : 83 % sur les vidéos exactes, 86 % sur les autres.
