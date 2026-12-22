# Pointing Lights

Pointing Lights permet de sélectionner, d'allumer, d'éteindre et de régler la luminosité de lampes virtuelles avec une seule webcam. La V1 affiche les lampes dans le flux vidéo et traite la pose du corps et des mains localement avec MediaPipe et OpenCV.

Le [simulateur 2D](#installation) place les lampes dans l'image. Le [mode calibré](#pointage-3d-dans-la-pièce) les place en 3D dans la pièce. Le contrôle des ampoules connectées fait partie des perspectives.

## Fonctionnalités

### Contrôle individuel

- **Sélection d'une lampe** : maintenir le pointage pendant **0,4 s** avec l'index, la main ouverte ou le geste à deux doigts (`--hold`). La tolérance de visée vaut **18°** en 2D et en 3D (`--tolerance`). Si deux lampes sont dans la zone, la plus proche de la direction pointée doit avoir au moins **4°** d'avance.
- **Réglage de la luminosité** : ouvrir la main, puis tourner le poignet comme un bouton rotatif pour augmenter ou diminuer l'intensité.
- **Validation** : fermer le poing pour figer la luminosité et terminer le réglage.
- **Allumage / extinction** : sélectionner une lampe avec l'index et plier le coude en gardant la pose de pointage. Le geste à deux doigts utilise le pouce pour basculer la lampe.

La cible reste verrouillée pendant le réglage, même lorsque le bras ne pointe plus vers la lampe.
Le réglage de la luminosité s'applique uniquement aux lampes allumées, en solo comme en réglage global. Les lampes éteintes conservent leur niveau précédent.

### Pointage à deux doigts

- **Sélection** : pointer avec l'index et le majeur tendus et les deux autres doigts repliés. Tenir 0,4 s pour verrouiller la lampe, même avec le coude plié.
- **Allumage / extinction** : lever le pouce pour armer la commande une première fois, puis le rabattre vers la paume en gardant les deux doigts tendus. La pression doit rester visible environ **0,1 s**. Après chaque bascule, la commande se réarme automatiquement au bout de **0,5 s**. Un pouce maintenu rabattu peut déclencher une nouvelle bascule après ce délai et la validation de la pression.
- **Luminosité** : orienter le poignet vers la gauche ou la droite. La cible reste verrouillée pendant le mouvement. Relâcher le geste pour libérer la cible.

En mode calibré, le rayon des doigts est calculé en 3D et peut être placé à partir de la main si le bras est masqué. Sans calibration, le simulateur compare les directions à l'écran. La forme du geste peut être reconnue à l'écran si les deux doigts tendus y sont nets et que leurs angles 3D sont incertains. La détection du pouce est relancée sur un recadrage de la main. Le pouce doit rester suffisamment visible, surtout à distance.

`TWO FINGERS | L1` indique que le geste est reconnu et vise L1. `thumb: ready` indique que le pouce est armé, `thumb: ready in …` affiche le délai de réarmement et `thumb: not seen` signale un pouce mal suivi. Un squelette assorti de `UNKNOWN` indique que la main est suivie mais que la forme du geste reste incertaine.

### Contrôle de toutes les lampes

- **Luminosité globale** : lever un bras, avant-bras vers le haut et coude fléchi à environ 90°, sans fermer le poing. Maintenir la posture **0,5 s** (`--global-hold`), puis tourner le poignet. Seules les lampes allumées varient.
- **Validation** : fermer le poing pour figer immédiatement les intensités. Après une seconde, un nouveau réglage peut démarrer en rouvrant la main et en maintenant la posture environ 0,5 seconde, même si le bras n'a pas été abaissé ou est sorti du champ.
- **Allumage / extinction globale** : lever un seul bras avec un angle au coude d'au moins **130°**, placer le poignet au-dessus de la tête et maintenir un poing fermé ou un shaka **0,5 s** (`--toggle-hold`). Pour le shaka, tendre le pouce et l'auriculaire et replier les trois autres doigts. Garder l'autre bras abaissé, même s'il est hors champ.

Si au moins une lampe est allumée, la commande globale éteint toutes les lampes. Dans le cas contraire, elle les allume en conservant leurs niveaux de luminosité précédents.

### Résumé des gestes

| Geste | Action |
| --- | --- |
| Pointer avec l'index, la main ouverte ou deux doigts pendant 0,4 s | Sélectionner une lampe |
| Main ouverte + rotation du poignet | Régler la luminosité de la lampe sélectionnée |
| Poing fermé | Valider le réglage |
| Pointer avec l'index puis plier le coude | Allumer ou éteindre la lampe sélectionnée |
| Garder les deux doigts pointés et rabattre le pouce | Allumer ou éteindre la lampe sélectionnée, avec réarmement après 0,5 s |
| Garder les deux doigts pointés et orienter le poignet sur le côté | Régler la luminosité de la lampe sélectionnée |
| Bras fléchi à environ 90° + main non fermée + rotation du poignet | Régler la luminosité des lampes allumées |
| Coude à 130° minimum + poing fermé ou shaka au-dessus de la tête pendant 0,5 s | Allumer ou éteindre toutes les lampes |

Après une commande globale d'allumage ou d'extinction, la détection se réarme automatiquement après 5 secondes. Si le geste reste visible au-dessus de la tête, un nouveau maintien de 0,5 seconde peut alors déclencher la commande suivante. Aucun nombre précis de doigts levés n'est nécessaire pour le réglage global.

## Détection et stabilité

- Suivi d'une personne et de ses deux mains avec une seule caméra.
- Estimation des angles articulaires et de la rotation anatomique du poignet en 3D lorsque les données nécessaires sont disponibles.
- Compensation des changements d'orientation du corps et des mouvements du bras pour limiter les variations involontaires.
- Pour le réglage de la luminosité, l'épaule, le coude, le poignet et la main du bras actif doivent rester suivis. Quand les hanches sont hors champ, le simulateur utilise l'inclinaison de la caméra pour calculer la hauteur du bras. La rotation du poignet reste calculée en 3D, avec une compensation réduite des mouvements du corps.
- La posture du bras peut être reconnue de face, de trois quarts, de profil et de dos lorsque MediaPipe suit les articulations et la main. Utiliser le bras le plus visible si l'autre est masqué.
- Filtrage des petites variations, seuils de maintien et tolérances de posture.
- Pour la commande globale marche/arrêt, le programme vérifie la position des doigts en 3D. Si un seul bras est levé et que la main est mal suivie, il relance la détection autour du poignet. La main doit rester visible pour que le maintien soit compté.
- Si un obstacle masque une partie du corps et que la main reste détectée, le simulateur réessaie de suivre l'épaule, le coude et le poignet autour de cette main. Ce suivi partiel permet les commandes globales, y compris si l'autre bras ou les hanches sont masqués. Si le bras actif ne peut plus être suivi, le réglage se met en pause.
- Suspension du réglage en cas de perte de suivi ou de geste ambigu. Après 0,5 s de perte pendant un réglage global, le geste se réinitialise en conservant la luminosité. Une fois le suivi rétabli, le maintien habituel suffit pour reprendre, même si le bras est resté levé.
- Traitement vidéo entièrement local pendant l'utilisation.

## Technologies

- **Python** 3.11 / 3.12
- **MediaPipe** — Pose Landmarker et Hand Landmarker
- **OpenCV** — capture vidéo et interface de simulation
- **NumPy** — calculs géométriques et traitement des coordonnées 2D/3D

## Installation

### Prérequis

Python 3.11 ou 3.12 (64 bits), une webcam et une connexion Internet pour installer les dépendances et télécharger les modèles MediaPipe.

Sous Windows, depuis le dossier du projet :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --download-model
.\.venv\Scripts\python.exe main.py
```

Le téléchargement des modèles n'est nécessaire qu'à la première installation.

### Utilisation du simulateur

| Commande | Action |
| --- | --- |
| Clic gauche dans l'image | Ajouter une lampe virtuelle ou ouvrir sa saisie de position en mode calibré |
| Clic droit près d'une lampe | Supprimer la lampe |
| P | Saisir `X Y Z` pour ajouter une lampe avec une calibration par points mesurés |
| C | Supprimer toutes les lampes |
| Q | Quitter |
| Échap | Quitter ou annuler la saisie de position en cours |

### Configuration

Il est possible d'adapter la caméra, sa résolution et la sensibilité de la rotation :

```powershell
.\.venv\Scripts\python.exe main.py --camera 0 --width 1280 --sensitivity 1.5
```

L'option `--reverse-rotation` inverse le sens de variation de la luminosité.

Si la caméra est installée en hauteur, renseigner son angle vers le bas par rapport à l'horizontale. Cette commande configure une inclinaison de 35° pour une caméra sans rotation latérale.

```powershell
.\.venv\Scripts\python.exe main.py --camera-tilt 35
```

La valeur par défaut est 0°. En vue plongeante, la sélection tient compte de la hauteur réelle du bras, le variateur global vérifie la direction de l'avant-bras en 3D et l'allumage global compare la hauteur du poignet à celle de la tête. Les lampes virtuelles restent placées dans l'image. Le suivi 3D doit rester disponible pour reconnaître ces gestes.

### Pointage 3D dans la pièce

#### Configuration avec des points mesurés

Choisir un coin du sol comme origine. Orienter X et Y le long des murs et Z vers le haut. Vu du dessus, passer de X à Y dans le sens inverse des aiguilles d'une montre. Mesurer au moins six repères visibles, en mélangeant des points au sol et en hauteur. Les angles du plafond peuvent être hors champ. Utiliser par exemple quatre repères au sol et deux pastilles à des hauteurs mesurées sur des meubles ou des cartons.

Renseigner le **champ de vision horizontal** de la webcam, en degrés. `75` est un exemple. Le logiciel affine cette focale avec les points mesurés. Pour un objectif qui déforme fortement l'image, réutiliser ses paramètres de calibration en remplaçant `--horizontal-fov 75` par `--intrinsics room.local.json`, à la même résolution.

```powershell
.\.venv\Scripts\python.exe main.py --camera 0 --width 1280 --calibrate-points room-manual.local.json --horizontal-fov 75
```

1. Avec la caméra à son emplacement définitif, appuyer sur **Espace** pour figer l'image. Cliquer sur un repère, saisir ses coordonnées `X Y Z` en mètres, séparées par des espaces, puis appuyer sur **Entrée**. Répéter pour chaque repère. Un clic droit retire un point.
2. Appuyer sur **Entrée** pour calculer la pose et afficher les croix de reprojection. Corriger les points marqués en rouge. Quand l'écart maximal est accepté, appuyer de nouveau sur **Entrée** pour enregistrer.
3. Ouvrir la pièce avec la même webcam et la même résolution. Le programme utilise la pose calculée pour déterminer la verticale quand les hanches sont hors champ.

```powershell
.\.venv\Scripts\python.exe main.py --camera 0 --width 1280 --room room-manual.local.json
```

Pour une lampe visible, cliquer sur sa position et saisir sa **hauteur au-dessus du sol**. Pour une lampe hors champ, appuyer sur **P** et saisir `X Y Z`. Ses coordonnées dans la pièce sont enregistrées dans le JSON. Les lampes hors champ apparaissent en bas de l'image et restent sélectionnables par le geste. Le rayon de pointage part du poignet suivi en 3D, y compris si les pieds sont hors champ.

#### Configuration à partir d'une image

Installer les dépendances du mode profondeur, puis lancer la capture de la pièce avec la webcam à son emplacement définitif.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-depth.txt
.\.venv\Scripts\python.exe main.py --camera 0 --width 1280 --estimate-room room-depth.local.json
```

Appuyer sur **Espace** avec la pièce dégagée, sans personne devant l'objectif. Le premier lancement télécharge environ 141 Mo de poids. L'inférence utilise le processeur du PC et l'image reste en mémoire locale. Le fichier de la pièce conserve la focale estimée et la carte de profondeur, sans enregistrer l'image couleur.

Ouvrir la pièce avec la même caméra et la même résolution. Cliquer sur une première lampe et saisir sa distance réelle depuis l'objectif, en mètres. Cette mesure ajuste l'échelle de la carte. Cliquer sur une seconde lampe, au moins 0,5 m plus près ou plus loin, et saisir sa distance réelle pour contrôler l'estimation. Si l'écart dépasse 20 cm ou 10 % de la distance selon la plus grande des deux valeurs, le simulateur continue à demander des mesures. Une fois la vérification réussie, **Entrée** accepte la distance proposée quand le champ est vide. Saisir une mesure permet toujours de la remplacer. La touche **C** efface les lampes et remet les mesures de référence à zéro.

Ce mode est destiné au prototype non commercial. Il utilise [MoGe-2 de Microsoft](https://huggingface.co/microsoft/moge-2-vits-normal) et [l'export ONNX d'origine archivé par ShaderError](https://huggingface.co/ShaderError/perspectra-moge-2-vits-normal-onnx). Les poids sont sous licence CC BY-NC-SA 4.0. La focale est une estimation et le modèle suppose un objectif centré sans distorsion. Si la vue change, refaire la capture. Pour mesurer la distorsion ou vérifier une estimation instable, utiliser le damier.

#### Configuration avec un damier

Imprimer le [damier de calibration](calibration-board.svg) en A4 paysage et le placer devant la webcam. Le damier doit rester plat et entièrement visible, avec ses **10 × 7 cases** et sa marge blanche. Garder la caméra fixe en variant la distance, l'inclinaison du damier et sa position dans l'image. Capturer au moins 12 vues avec **Espace**, puis appuyer sur **Entrée** pour enregistrer. Utiliser la caméra et la résolution prévues pour le simulateur.

```powershell
.\.venv\Scripts\python.exe main.py --camera 0 --width 1280 --calibrate-camera room.local.json
```

#### Ouvrir la pièce et commander les lampes

Ouvrir le fichier obtenu avec la même webcam et la même résolution. Remplacer `room-depth.local.json` par `room.local.json` si la calibration a été faite au damier. Adapter `35` à l'inclinaison réelle du montage.

```powershell
.\.venv\Scripts\python.exe main.py --camera 0 --width 1280 --camera-tilt 35 --room room-depth.local.json
```

1. Avec une calibration au damier ou une estimation de profondeur, cliquer sur l'emplacement d'une lampe et saisir la distance mesurée **entre l'objectif et la lampe**, en mètres. Si la profondeur a été vérifiée, **Entrée** accepte la suggestion affichée. Les positions des lampes sont sauvegardées dans le fichier de la pièce.
2. Pointer une lampe pendant 0,4 s. Avec le geste à deux doigts, le rayon suit l'index et le majeur. En pointage classique, il suit l'index quand il est lisible et peut s'appuyer sur l'avant-bras quand la main est trop petite. Utiliser ensuite le pouce ou le pli du coude selon le geste choisi.
3. Vérifier la sélection depuis les emplacements habituels. Les lampes restent dans le repère de la caméra fixe. Le simulateur peut estimer la position depuis la main si le bras est masqué et que la main reste assez visible. La sélection attend une visée claire quand deux lampes sont proches dans la même direction.

Le mode calibré affiche l'image sans miroir. Si la caméra est déplacée, il faut replacer les lampes. Si la résolution, l'objectif ou le zoom change, il faut aussi recalibrer.

La liste complète des paramètres est accessible avec :

```powershell
.\.venv\Scripts\python.exe main.py --help
```

## Structure du projet

```text
.
├── main.py           # Capture vidéo, suivi et simulateur
├── geometry.py       # Calculs géométriques et logique des gestes
├── pointing3d.py     # Calibration, repère caméra et ciblage 3D
├── room_calibration.py # Calibration à partir de points mesurés dans la pièce
├── room_depth.py     # Estimation locale de la focale et de la profondeur
├── test_geometry.py  # Tests unitaires
├── test_pointing3d.py # Tests du pointage calibré
├── requirements.txt  # Dépendances Python
└── README.md
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

Les tests couvrent le ciblage 2D et 3D, la reconnaissance des gestes, le réarmement du pouce et des commandes globales, le réglage réservé aux lampes allumées et la reprise après une perte de suivi. Les poses synthétiques complètent les essais webcam, notamment de profil, de dos, en plongée et à distance.

## Limites actuelles

- Le mode sans calibration cible les lampes dans l'image 2D.
- La rotation 3D est estimée à partir d'une seule caméra. Les occlusions, un éclairage insuffisant ou une main trop éloignée peuvent perturber la détection.
- Les seuils de reconnaissance et les performances doivent encore être validés en conditions réelles.
- Le mode calibré sauvegarde les positions des lampes. Les niveaux de luminosité et les états allumé ou éteint repartent des valeurs initiales au démarrage.
- L'intégration avec des ampoules physiques et la compatibilité avec un Raspberry Pi restent à valider.

## Perspectives

- Améliorer la reconnaissance des gestes et la stabilité selon la position de la caméra.
- Associer les cibles virtuelles aux lampes physiques de la pièce.
- Intégrer le contrôle d'ampoules connectées.
- Évaluer les performances sur Raspberry Pi.
