# Comment lire une reconstruction

Les mesures dépendent à la fois de la qualité des observations dans chaque vidéo, de la calibration du terrain et de la synchronisation. Deux caméras proches l’une de l’autre peuvent localiser le ballon au pixel près dans chacune des images et laisser une grande incertitude sur sa profondeur.

## Expérience reproductible

Lancer `uv run --locked python -m benchmarks.sync` pour écrire `work/synchronisation.json`. Le [script](../benchmarks/sync.py) projette une trajectoire connue de 169 images à 24 i/s dans deux caméras fixes. Il ajoute un bruit gaussien d’écart type 2 pixels sur chaque coordonnée et retire aléatoirement 20 % des observations de chaque vue. Huit tirages reproductibles sont effectués pour chaque configuration.

La caméra A est en (−14, 17, 7) m. La caméra B est en (13, 16, 7) m pour les vues écartées et en (−10, 17, 7) m pour les vues proches. Les trois caméras visent (0, 0, 2) m. La convention de décalage associe l’image `i` de A à l’image `i + décalage` de B.

| Caméras | Décalage introduit | Erreur médiane brute | Médiane après alignement | 90ᵉ percentile après alignement | Points retenus après alignement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Écartées | 0 image | 6,2 cm | 6,2 cm | 10,6 cm | 884 |
| Écartées | 1 image | 14,2 cm | 6,2 cm | 10,6 cm | 878 |
| Écartées | 4 images | 32,5 cm | 6,2 cm | 10,6 cm | 865 |
| Proches | 0 image | 26,5 cm | 26,5 cm | 70,6 cm | 871 |
| Proches | 1 image | 75,0 cm | 26,7 cm | 70,7 cm | 865 |
| Proches | 4 images | 262,9 cm | 26,6 cm | 70,8 cm | 852 |

L’erreur est la distance euclidienne entre une triangulation acceptée et la position connue. Les quantiles regroupent les points des huit tirages. Les ensembles de points acceptés peuvent changer avec l’alignement. Le fichier JSON donne également les nombres de paires disponibles, de décalages corrects et de refus.

Même après alignement, les caméras proches laissent ici une erreur médiane supérieure à 26 cm. Sur un match, la calibration, les mouvements de caméra et les confusions de détection ajoutent d’autres sources d’erreur. L’expérience suppose les matrices des caméras connues et ne mesure aucune de ces trois contributions. L’estimateur de décalage reste expérimental. Dans l’application, l’utilisateur aligne les vidéos sur un contact commun.

## Du fichier vidéo aux trajectoires

1. [Import et analyse](../volley/engine.py). FFmpeg extrait la première piste vidéo, conserve les proportions et complète l’image par des bandes pour obtenir 1 280 × 720 à 24 i/s. Les coordonnées en pixels incluent ces bandes. Le serveur [FastAPI](../server.py) exécute les analyses en file d’attente sur la machine locale.
2. [Calibration](../volley/geometry.py). L’origine du terrain est sous le centre du filet. L’axe X va du camp A au camp B, Y longe le filet et Z pointe vers le haut. Quatre correspondances au minimum, dont deux par ligne de touche, déterminent la projection du sol. Le mode automatique peut revenir aux pixels si les images ne confirment pas le terrain. Même un faible écart sur les repères choisis ne garantit pas que les lignes ont été correctement identifiées. Vérifier en particulier que les lignes d’attaque sont bien à trois mètres du filet.
3. [Joueurs](../volley/tracks.py). Le bas de la boîte de détection sert de point au sol. Les positions sont associées dans le temps, interpolées sur les courtes interruptions et lissées. Une piste interrompue reprend dans une nouvelle portion. À partir de 12 i/s en vue unique, le moteur recherche les sauts probables en comparant la trajectoire apparente des pieds et la taille de la silhouette. Il coupe la piste pendant un saut reconnu. Un saut partiellement masqué ou combiné à une course peut rester indétectable et gonfler la distance.
4. [Ballon](../volley/ball.py). Une seule vue peut donner une [estimation par arcs](../volley/flight.py). En mode automatique, une rupture de calage coupe le vol. Chaque estimation exige un pointage 2D et une profondeur suffisamment stable au bruit. Un second ajustement balistique utilise l’intérieur du vol, sans imposer les hauteurs de contact. Un désaccord de plus d’un mètre entre les deux estimations laisse le point 3D vide. Ce seuil ne garantit pas une précision d’un mètre. Avec plusieurs vues, la triangulation initiale exclut les paires de rayons dont l’angle est inférieur à 6° et cherche des observations concordantes à 12 pixels près. Un pointage aidé par le modèle de vol conserve un statut distinct.
5. [Sensibilité](../volley/depth.py). Pour chaque observation retenue, on déplace séparément une coordonnée de +2 puis de −2 pixels et on recalcule la position 3D. L’indicateur retient le plus grand déplacement. Une position est marquée fragile si l’angle est inférieur à 12°, si le déplacement atteint 25 cm ou si le calcul est indéterminé. Ce test local ignore les erreurs communes de calibration et de temps.
6. [Synchronisation](../volley/timing.py). Pour chaque paire de vues exploitables, le programme compare les écarts aux droites épipolaires sans décalage puis avec une image d’avance ou de retard. Il faut au moins 24 instants comparables pour déclencher un avertissement. L’alerte marque aussi les positions soutenues par la paire comme fragiles. Les temps restent inchangés. En cas d’alerte, les recherches de points manquants par triangulation aidée et les recalculs sur une vue supplémentaire sont suspendus. Une paire sans alerte peut manquer d’observations ou être décalée de plusieurs images.

### Contrôles sur le ballon

À 24 i/s, le [détecteur par mouvement](../volley/ball_motion.py) peut prendre le relais quand la couleur suit un maillot. Sur onze images stabilisées, il cherche des arcs passant par des observations au début, au milieu et à la fin de la fenêtre. Il réajuste chaque arc sur les neuf images les plus proches de cette hypothèse. Les fenêtres successives votent pour les points observés. En cas d’égalité, le détecteur s’abstient. Ce contrôle permet de distinguer un ballon en vol d’un autre qui roule en arrière-plan.

Une montée suivie d’une brève disparition au sommet peut donner un déplacement apparent presque nul. Le suivi peut reprendre à la descente si la montée était déjà établie. Les images absentes restent vides. Une détection faible et isolée qui impose un détour brutal entre deux lacunes est écartée après compensation du mouvement de caméra.

Sur un intervalle de 0,27 s au plus, le moteur écarte une triangulation isolée si les deux trajets voisins dépassent chacun la limite de 40 m/s avec une marge de 25 cm, alors que le trajet entre les deux extrémités la respecte. Cette limite est une heuristique. Dans le lecteur, une distance estimée de 15 cm ou moins entre le centre du ballon et le bord supérieur du filet invite à revoir la vidéo. Elle ne permet pas de trancher de quel côté s’est produit un contact.

### Essais sur quatre matchs

Chaque extrait a été analysé automatiquement avec une seule caméra, dans une bibliothèque vide. Un point est compté comme correct si son écart au centre relevé manuellement ne dépasse pas 20 pixels sur l’image de 1 280 × 720. Une absence sur une image où le centre est repérable compte comme un échec.

| Match | Début et durée de l’extrait | Images examinées | Centre repérable | Position correcte |
| --- | --- | ---: | ---: | ---: |
| Katowice – Będzin | 0 s, 15,5 s | 30 | 24 | 14 |
| Graz – Klagenfurt | 544 s, 16 s | 16 | 13 | 12 |
| Graz – Arbesbach | 1 021 s, 15 s | 15 | 11 | 8 |
| Graz – Gleisdorf | 666 s, 17 s | 16 | 12 | 6 |

Les deux premiers extraits ont servi au réglage du suivi. Le contrôle a porté sur une image toutes les 0,5 s à Katowice et une par seconde à Klagenfurt, à partir de 0,5 s. Pour les deux autres matchs, une image par seconde a été examinée à partir de 0,25 s. Les trois rencontres à Graz ont un décor similaire. Cet échantillon ne mesure ni la hauteur du ballon, ni la fiabilité des identités, ni la précision sur d’autres angles.

Les extraits proviennent de [l’exemple vidéo d’OpenVolley](https://github.com/openvolley/ovdata/tree/4b9cb9794d5520f24bb828763233e9bd3c8614cb/inst/extdata/video) et des vidéos 6, 2 et 1 de [VB14, TU Graz](https://www.tugraz.at/institute/icg/research/team-bischof/learning-recognition-surveillance/downloads/vb14). Les vidéos et les relevés restent hors du dépôt. Pour VB14, voir les publications de G. Waltner, T. Mauthner et H. Bischof, [AAPR/OAGM 2014](https://cloud.tugraz.at/index.php/s/3exyQBaLz48j5FA) et [DVS/GSSS 2014](https://cloud.tugraz.at/index.php/s/FB2KWxDeLWzQDJB).

### Postures

Le [calcul des articulations](../volley/pose.py) associe chaque détection de personne à une seule piste observée directement, à partir de la position des pieds. RTMPose-s produit des points par image. Douze sont conservés au maximum, sans les points du visage. Quand deux cadrages donnent presque exactement la même posture au même endroit, les deux attributions sont écartées sur cette vue.

La 3D est désactivée en cas d’alerte de synchronisation ou d’orientation incertaine. La triangulation exclut les vues faiblement calibrées et les paires de rayons séparés de moins de 25°. Elle demande au moins trois points du tronc et contrôle les longueurs des segments. Pour un angle de coude ou de genou, deux vues au moins doivent confirmer ensemble les trois articulations à environ six pixels près. Les points absents ne sont pas interpolés.

Dans le JSON, `poses.joints` donne l’ordre des articulations. Pour la caméra d’indice `i`, `poses.views[i][id][k]` contient les coordonnées en pixels et le score du modèle à l’image `k`. Dans `poses.space[id][k]`, les trois valeurs sont X, Y, Z en mètres. Un score élevé ne garantit ni l’identité du joueur ni la précision 3D. Les angles peuvent changer sensiblement si on retire une caméra.

### Cohérence des camps

L’[alignement des vues](../volley/orientation.py) utilise la première caméra comme référence. Sur les images où les deux camps sont visibles, il compare les positions des joueurs au sol avec et sans demi-tour. Chaque joueur ne compte qu’une fois par vue. Il faut au moins six instants et une préférence nette sur les deux tiers des images exploitables. En cas de conflit, une orientation n’est appliquée que si toutes les solutions compatibles la partagent. Les vues indécises conservent leurs repères et déclenchent un avertissement. L’utilisateur peut désactiver ce contrôle. Une rotation manuelle le désactive pour le groupe entier.

## Interpréter les exports

Dans le JSON, `n` est le nombre d’images analysées et `fps` leur fréquence. L’image `k` correspond à `k / fps` secondes depuis le début de l’échange. Les coordonnées manquantes valent `null`. Le [CSV](../src/csv.js) conserve les mêmes indices et laisse les valeurs absentes vides.

- `players[].path[k]` contient X, Y et un indicateur de détection directe. La valeur 0 indique une interpolation. En mode `imageOnly`, X et Y sont en pixels et les mesures métriques sont désactivées.
- `players[].airborne` indique les intervalles de saut probable en indices d’image, début inclus et fin exclue. Le CSV marque ces positions sans coordonnées par `saut_probable`.
- `views[].ball[k]` contient le pointage 2D. Le temps demandé dans le fichier source vaut `offset + start + k / fps`. Pour retrouver l’image réellement observée, la colonne `image_video` donne son indice à partir de zéro dans la vidéo de travail. Le lecteur arrondit à l’image la plus proche à la cadence `mediaFps`, puis vise le milieu de cette image en pause. La lecture suppose une cadence constante.
- `orientation.rotated` et `orientation.uncertain` listent les numéros de caméra réorientés automatiquement ou encore incertains. Les numéros commencent à 1. Les matrices incluent déjà la rotation éventuelle.
- `ball[k]` contient X, Y, Z en mètres et la méthode utilisée. `model` indique un ajustement monoculaire, `multi` une triangulation et `guided` une triangulation aidée.
- `ballGeometry[k]` décrit les vues concordantes, l’angle et la sensibilité lorsqu’ils sont disponibles. `syncRisk` correspond à la colonne `synchro_a_verifier`. Pour une alerte `syncWarnings` sur les caméras 1 et 2, `offsetFrames = -1` indique que l’image k de la première concorde mieux avec l’image k − 1 de la seconde.

Les [statistiques](../src/stats.js) sont calculées séparément sur les portions continues. Un déplacement entre deux images qui impliquerait au moins 10 m/s est écarté. La pointe utilise une fenêtre d’environ 0,33 s avec deux extrémités détectées, au moins deux tiers d’observations directes et aucun pas rejeté. Une vitesse indisponible reste vide, y compris si la distance a pu être calculée.

Les identifiants A1 à B6 désignent des pistes propres à une analyse. Ils peuvent changer après un croisement ou un nouveau calibrage. Dans le bilan, `avant_pct` décrit la part des positions à trois mètres ou moins du filet, indépendamment de la rotation. La colonne `part_distance_avec_interpolation_pct` rapporte la longueur des pas ayant au moins une extrémité interpolée à la distance retenue. Elle reste vide si la distance est nulle ou indisponible.

Le CSV distingue `distance_entre_detections_m` (deux extrémités détectées) et `distance_avec_interpolation_m` (au moins une extrémité interpolée). Les deux mesures utilisent des positions lissées. La première reste vide si aucun pas entre détections consécutives n’est exploitable. `detections_pointe` compte les images détectées sur l’intervalle retenu. `debut_intervalle_rapide_ecarte_s` permet de revoir le passage plus rapide le mieux classé parmi ceux exclus pour manque de détections internes.

## Vérification vidéo

Le [classement des pistes](../volley/identity.py) utilise le premier quart de seconde. Pour chaque camp, il faut au moins deux tiers de détections par piste. Le moteur minimise la somme des distances au carré entre les positions médianes et les centres de six cases égales. `spatialTeams` indique les camps où déplacer chaque position de 20 cm au plus ne suffit pas à modifier l’affectation. Les autres numéros restent provisoires. Les cases ne représentent ni les rôles ni les positions en rotation.

À partir de 6 images/s, `identityChecks` signale les détections disputées entre deux pistes quand l’une est interpolée, ainsi que certains rapprochements à moins de 50 cm avec risque de permutation. Un demi-tour réel peut produire le même signal. L’alerte démarre une nouvelle portion pour les statistiques, les courbes articulaires et les maillots, sans renommer les pistes. Après vérification, `review.shirts` associe un numéro de maillot à une piste et à l’image de début de sa portion. Une nouvelle analyse conserve ses propres identifiants et annotations.

Quand deux triangulations consécutives du centre du ballon encadrent le plan du filet, [le diagnostic](../volley/depth.py) estime par interpolation linéaire l’instant et la hauteur de l’intersection. `netReviews` conserve les actions basses entre les lignes de touche. `sameSide` indique que le tracé a été retrouvé du même côté avant et après. Les intersections aller-retour rapprochées peuvent être regroupées. Le modèle ignore la déformation du filet. L’alerte ne prouve ni contact ni faute.

À partir de 12 images/s et sans alerte de synchronisation, les [changements de trajectoire](../volley/contacts.py) sont recherchés autour d’une triangulation directe. Après compensation de la gravité, deux segments de droite raccordés au centre doivent mieux expliquer les positions qu’un segment unique. Le filtre demande une variation du vecteur vitesse d’au moins 7 m/s, un résidu quadratique moyen sous 20 cm et une majorité de triangulations directes de chaque côté. Un trou intérieur ou une position fragile suffit à écarter la fenêtre. Un changement lent ou mal visible peut donc manquer.

Dans le JSON exporté, `contactCandidates` contient des indices d’image à vérifier, `review.contacts` les repères saisis avec le type et l’indicateur `uncertain`, et `events` les événements d’origine, notamment ceux de la simulation. Les annotations sont enregistrées localement dans un fichier distinct. Si deux onglets modifient la même séquence, le second doit recharger la dernière révision avant d’enregistrer.
