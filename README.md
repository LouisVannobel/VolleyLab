# VolleyLab

VolleyLab reconstruit un échange de volley en salle à partir de **1 à 4 vidéos**. On peut suivre un joueur, examiner ses appuis et ses angles articulaires, puis passer de la vue 3D à la vidéo au même instant. Le calcul et le stockage sont locaux.

Le suivi du ballon est expérimental. Avec une seule caméra, la hauteur est estimée sur les parties du vol où la profondeur est suffisamment contrainte. Les zones vides signalent les mesures manquantes. Voir les [résultats sur quatre matchs](docs/methode.md#essais-sur-quatre-matchs).

![Échange simulé dans VolleyLab, avec trajectoire du ballon, positions des douze joueurs et statistiques du joueur A1](docs/demo.png)

## Essayer la démo

Prévoir [uv](https://docs.astral.sh/uv/), Node.js 24 avec npm, [FFmpeg](https://ffmpeg.org/) avec `libx264` dans le `PATH` et un navigateur compatible WebGL 2. Depuis la racine du dépôt, exécuter les commandes suivantes.

```sh
uv sync --locked --python 3.11
npm ci
npm run build
uv run --locked python -m benchmarks.demo
uv run --locked python launch.py
```

Le lanceur ouvre l’application sur `127.0.0.1`, à partir du port 8946. Sous Windows, le raccourci **Ouvrir VolleyLab.cmd** permet de la relancer. Fermer le terminal du serveur pour l’arrêter.

La démo génère une seule fois deux vidéos synthétiques de sept secondes. Sélectionner un joueur, passer en **Vidéo** et changer de caméra pour examiner la même action. **Exporter** fournit les positions, les observations du ballon et les statistiques par portion en CSV, ainsi que l’analyse complète en JSON.

Les positions des joueurs sont simulées. Le ballon est triangulé par le moteur à partir de deux projections connues. Cet exemple permet de tester la géométrie et la lecture sans télécharger de modèle. Il ne mesure pas les performances de détection sur un match.

## Analyser un match

Installer au préalable les poids [YOLOX d’OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox).

```sh
uv run --locked python -m volley.model
```

VolleyLab vérifie l’empreinte SHA-256 de `models/yolox.onnx` à l’installation et à chaque chargement. Si l’empreinte diffère, le fichier reste en place et l’analyse est interrompue. La [licence du modèle](models/LICENSE.txt) s’applique aux poids. Les enregistrements, analyses et paramètres locaux restent dans `work/`, hors du dépôt.

Dans **Importer une vidéo**, choisir un extrait de 60 secondes maximum, avec une limite de 600 Mo par fichier. Le terrain de référence mesure 18 × 9 m, avec un filet à 2,43 m.

| Images disponibles | Utilisation | Résultat interprétable |
| --- | --- | --- |
| Une vue avec lignes visibles | Lancer l’analyse automatique ou choisir **Régler l’extrait et les repères** pour vérifier le tracé avant le calcul | Positions au sol et statistiques en mètres. Hauteur du ballon estimée si un arc de vol est identifiable. |
| Vue recadrée ou terrain incertain | Laisser le suivi en pixels ou placer deux repères par ligne de touche | Trajectoires dans l’image tant que le terrain reste indéterminé. |
| Deux à quatre vues du même échange | Aligner le même contact de balle et vérifier les repères sur chaque vue | Triangulation quand les observations concordent. Les positions sensibles à l’angle sont signalées. |

Après préparation, **Importer une vidéo** permet de reprendre les réglages dans le même onglet. **Abandonner** retire les fichiers provisoires de cet import. Un rechargement pendant l’envoi ou un arrêt du serveur peut laisser des fichiers sans analyse dans `work/`.

Pour plusieurs caméras, vérifie que le même camp est toujours du même côté du plan. Si les positions des joueurs le permettent, VolleyLab aligne les camps sur la première vue et indique les rotations appliquées. Une rotation manuelle ou la désactivation de cette option laisse tes orientations intactes. Un décalage d’une seule image peut fausser la trajectoire de plusieurs mètres. Vérifie le contact de balle même en l’absence d’alerte.

**A1 à B6 désignent des pistes de suivi.** Une occultation ou un croisement peut faire changer une piste de joueur. Les statistiques et les numéros de maillot restent séparés de part et d’autre d’un croisement signalé. En vue unique, les sauts probables reconnus sont exclus du calcul. Les autres peuvent augmenter artificiellement les distances et vitesses, même avec 100 % de suivi.

### Examiner les postures

En complément de YOLOX, installer une fois [RTMPose-s d’OpenMMLab](https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/README.md).

```sh
uv run --locked python -m volley.model --pose
```

Ouvrir un échange réel et cliquer sur **Calculer les squelettes**. Le calcul local recherche douze articulations par joueur, des épaules aux chevilles. Le résultat est conservé dans `work/<séquence>.pose.json` et se rouvre avec l’échange.

Sélectionner un joueur puis **Genoux** ou **Coudes**. Cliquer sur la courbe pour revoir une image. En **Vidéo**, les angles dépendent du point de vue. En **3D**, il faut au moins deux caméras concordantes. Un disque seul indique que la position au sol est disponible sans posture 3D. Une articulation masquée peut manquer ou être mal placée. Vérifier les variations brusques sur plusieurs vues avant d’interpréter un geste.

**Exporter → Articulations par image** fournit les coordonnées et les angles en CSV. Les lignes avec caméra donnent les pixels et le score du modèle. Les lignes sans caméra donnent les coordonnées 3D en mètres. Un angle de 180° correspond à un membre tendu.

### Revoir un échange

- **Placement.** Quand les six pistes d’un camp sont suffisamment visibles au début, le moteur les numérote selon leur disposition. Un début différent peut changer les identifiants. Vérifie les alertes de croisement dans la vidéo. **+ Maillot** associe un numéro à la seule portion sélectionnée, sans le propager à une nouvelle analyse.
- **Ballon.** Sur plusieurs vues, les boutons sous la courbe proposent des changements brusques de trajectoire. Les actions basses au filet sont signalées séparément. Clique pour revoir la vidéo avec une seconde de contexte de chaque côté, puis change de caméra au même instant. **Contacts** permet d’annoter l’image en pause et de cocher **Incertain**. Les suggestions seules ne confirment ni geste ni faute.
- **Déplacements.** **Revoir le pic** montre la fenêtre de vitesse retenue. Un passage plus rapide mais insuffisamment observé peut aussi être proposé. La fiche précise la distance entre détections consécutives et la part du trajet incluant des points interpolés.

Les repères manuels et les maillots sont conservés dans `work/<séquence>.review.json`, à côté du calcul original. L’export JSON les inclut dans `review`. Le CSV des statistiques ajoute la colonne `maillot` si un numéro a été renseigné.

Sur Windows x64, ONNX Runtime essaie DirectML. L’adaptateur par défaut est 0. La variable `VOLLEY_GPU` prend le dessus sur `directml_device` dans `work/settings.toml`. La valeur `-1` force le processeur. Les autres plateformes utilisent le processeur.

## Développement

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m pytest -q -m "not recordings"
npm run lint
npm test
npm run build
```

Les tests synthétiques fonctionnent sans modèle ni vidéos personnelles. Les régressions sur enregistrements locaux sont séparées (`--recordings` pour pytest, `VOLLEY_RECORDINGS=1` pour Node). Elles nécessitent les fichiers de référence, absents du dépôt.

Pour vérifier l’interface après compilation, avec Chrome installé, lancer `uv run --locked --group browser python -m pytest -q tests/browser_replay.py`. Pendant le développement, lancer `uv run --locked python server.py` et `npm run dev` dans deux terminaux. Vite transmet les appels `/api` au serveur local sur le port 8946.

Voir [la méthode et les essais de précision](docs/methode.md) pour le repère spatial, les critères de rejet et l’expérience reproductible sur la synchronisation.
