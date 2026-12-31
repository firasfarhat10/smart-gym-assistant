# Évaluation : test

30 vidéos annotées. Vitesse moyenne : 39.4 FPS (pose et analyse, CPU).

## Comptage

| | Vidéos | Erreur moyenne (reps) | Exact | À 1 rep près | Biais |
|---|---|---|---|---|---|
| Exercice choisi | 30 | 0.63 | 63.3 % | 90.0 % | +0.37 |
| Exercice reconnu automatiquement | 30 | 0.67 | 70.0 % | 86.7 % | +0.07 |

### Détail (exercice choisi)

| | Vidéos | Erreur moyenne (reps) | Exact | À 1 rep près | Biais |
|---|---|---|---|---|---|
| Curl biceps, front | 5 | 0.0 | 100.0 % | 100.0 % | +0.0 |
| Curl biceps, side | 5 | 1.4 | 20.0 % | 80.0 % | +1.4 |
| Pompes, front | 5 | 1.2 | 60.0 % | 80.0 % | +1.2 |
| Pompes, side | 5 | 0.4 | 60.0 % | 100.0 % | +0.0 |
| Squat, front | 5 | 0.6 | 60.0 % | 80.0 % | -0.6 |
| Squat, side | 5 | 0.2 | 80.0 % | 100.0 % | +0.2 |

## Reconnaissance de l'exercice

Exactitude : 100.0 %

| Réel \ Reconnu | Curl biceps | Pompes | Squat | Inconnu |
|---|---|---|---|---|
| Curl biceps | 10 | 0 | 0 | 0 |
| Pompes | 0 | 10 | 0 | 0 |
| Squat | 0 | 0 | 10 | 0 |

## Analyse des erreurs

« Landmarks fiables » : part des points du corps que MediaPipe juge visibles.

| Vidéo | Réel | Choisi | Auto | Reconnu | Vue | Landmarks fiables | Notes |
|---|---|---|---|---|---|---|---|
| push_up_s009_bad_front.mp4 | 7 | 12 | 12 | Pompes | front | 55 % | commence en bas ; compte par IA |
| bicep_curl_s011_good_side.mp4 | 9 | 13 | 12 | Curl biceps | side | 71 % | bras visible seulement ; scene sombre ; compte par IA |
| squat_s008_bad_front.mp4 | 21 | 19 | 19 | Squat | front | 100 % | derniere rep finie sur la derniere image ; compte par IA |
| bicep_curl_s007_good_side.mp4 | 6 | 7 | 7 | Curl biceps | side | 70 % | bras visible seulement ; derniere rep coupee ; compte par IA |
| bicep_curl_s008_bad_side.mp4 | 13 | 14 | 8 | Curl biceps | side | 71 % | bras visible seulement ; image floue par moments ; 1re rep deja commencee ; compte par IA |
| bicep_curl_s010_bad_side.mp4 | 8 | 9 | 8 | Curl biceps | side | 84 % | bras visible seulement ; commence bras leve ; compte par IA |
| push_up_s007_bad_side.mp4 | 8 | 9 | 9 | Pompes | side | 77 % | commence en bas ; compte par IA |
| push_up_s009_bad_side.mp4 | 7 | 6 | 6 | Pompes | side | 77 % | A VERIFIER : faible amplitude ; compte par IA |
| push_up_s011_bad_front.mp4 | 6 | 7 | 6 | Pompes | front | 75 % | compte par IA |
| squat_s007_good_front.mp4 | 15 | 14 | 14 | Squat | front | 97 % | derniere rep finie sur la derniere image ; compte par IA |
| squat_s011_good_side.mp4 | 13 | 14 | 14 | Squat | side | 70 % | A VERIFIER : scene sombre ; faible amplitude ; commence a moitie descendu ; compte par IA |

Landmarks fiables en moyenne : 84 % sur les vidéos exactes, 77 % sur les autres.
