# Sources des vidéos

Aucune vidéo n'est publiée dans le dépôt : ce fichier permet de les retrouver. Consultation : 30/12/2026.
Le nombre réel de répétitions est dans `annotations.csv`. Il a été compté à partir d'images avec une assistance IA, sans notre
programme ; les auteurs ont recompté 6 clips de test (voir `docs/EXPERIENCES.md`).

## Source principale (dev et test)

**A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels**, Mendeley Data, version 3, 10 août 2026.
Duddela Sai Prashanth, Priya Kamath, Rakshith Bhandary, S Ashlesh Pai, Pratham PN, Advith P, Abhishek Mashetty.

- DOI : https://doi.org/10.17632/kgbb3yn47p.3
- Licence : CC BY 4.0 (citation obligatoire)
- 26 personnes, vues de face, de profil et en diagonale, filmées au smartphone en salle
- Exercices utilisés : squat, pompes, curl biceps alterné
- Limites connues : doublons aux étiquettes contradictoires (écartés par `scripts/prepare_data.py`) et
  critères « good/bad » non définis. Ces étiquettes ne servent donc pas de vérité terrain pour la forme.

## Vidéos personnelles

Filmées par le binôme, dans `soutenance/`. Jamais utilisées pour régler des paramètres.
