# POC de profondeur monoculaire

Ce module traite une image localement pour obtenir une carte de profondeur. Il tourne séparément du simulateur Light Points et s'arrête après l'inférence. Les commandes de capture et d'analyse fonctionnent sans calibrer ni mesurer la pièce.

## Choix du modèle

**Depth Anything V2 Small Metric Hypersim** utilise environ 24,8 millions de paramètres et vise les scènes intérieures. Les poids préentraînés officiels de la variante Small sont disponibles sous Apache 2.0. Le POC utilise un export ONNX FP32 dérivé de ces poids, épinglé à une révision et vérifié par SHA-256 avant chargement. Le fichier mesure **101 177 651 octets**, soit environ **96,5 Mio**. L'export est dynamique et a été exécuté sur Windows avec le fournisseur CPU d'ONNX Runtime pour plusieurs tailles. [Poids et licence](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small) · [Export ONNX](https://huggingface.co/CodeChefJeff/depth2depth-vits-hypersim)

Le prétraitement convertit l'image BGR en RGB, la redimensionne en bicubique, puis applique la normalisation ImageNet sur des valeurs divisées par 255. Le tenseur est en `float32`, au format `NCHW`. L'encodeur utilise des patchs de 14 pixels. `--size` fixe le côté long et le côté court est arrondi au multiple de 14 le plus proche. Cette stratégie limite le nombre de patchs sur le Pi. Elle se distingue du prétraitement de référence à 518 pixels par défaut, qui agrandit suivant le côté court avec le mode `lower_bound`. Tester plusieurs tailles avant de choisir un réglage. [Prétraitement de référence](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/dataset/hypersim.py)

L'estimation est **métrique et axiale**. Chaque pixel donne une estimation de `Z`, en mètres le long de l'axe optique, avec une borne nominale de 20 m pour ce modèle. Les étiquettes Hypersim sont converties de la distance euclidienne vers `Z` lors de la préparation des données d'entraînement. La distance euclidienne le long du rayon vaut `Z / cos(θ)` si l'angle du rayon avec l'axe est connu. Ce POC n'effectue aucune conversion en distance euclidienne et n'utilise aucun modèle de profondeur relative. Une carte relative n'aurait pas d'échelle métrique exploitable directement. [Conversion utilisée à l'entraînement](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/dataset/hypersim.py) · [Convention Hypersim](https://mikeroberts3000.github.io/papers/hypersim/faq/)

Le modèle relatif Depth Anything V2 Small ne répond pas au besoin d'une échelle en mètres. MoGe-2 est déjà utilisé par le simulateur pour un autre mode. Son export local fait environ 141 Mo et fournit aussi une carte de points, un masque et une échelle. Le POC retient ici une sortie axiale directe et un export dynamique plus petit. Une conversion LiteRT existe pour les mêmes poids, avec une résolution fixe. Elle reste à comparer sur Pi. [Export MoGe-2 existant](https://huggingface.co/ShaderError/perspectra-moge-2-vits-normal-onnx) · [Export LiteRT](https://huggingface.co/litert-community/Depth-Anything-V2-Metric-Hypersim-Small)

## Installation sur ordinateur

Depuis la racine du dépôt, sous PowerShell avec Python 3.12.

```powershell
py -3.12 -m venv .venv-depth-poc
.\.venv-depth-poc\Scripts\python.exe -m pip install -r requirements-depth-poc.txt opencv-python==4.11.0.86
```

Télécharger le modèle une fois. La commande fonctionne aussi sous Linux avec `python` du venv et un chemin adapté.

```powershell
.\.venv-depth-poc\Scripts\python.exe -c "from pathlib import Path; from urllib.request import urlretrieve; from depth_poc.model import MODEL_URL; p=Path('depth-models/da2_metric_hypersim_vits.onnx'); p.parent.mkdir(exist_ok=True); urlretrieve(MODEL_URL, str(p))"
```

## Installation sur Raspberry Pi OS 64 bits

Depuis le Raspberry Pi, avec le dépôt déjà présent. La cible est Raspberry Pi OS **64 bits** avec `uname -m` qui retourne `aarch64`. ONNX Runtime 1.26.0 fournit des paquets `manylinux` pour CPython 3.11 et 3.13 sur ARM64, avec glibc 2.27 ou plus récente. Leur disponibilité ne valide pas l'inférence, le capteur OV5647 ou le budget mémoire sur le Pi 4B. Substituer une autre version d'ONNX Runtime requiert de revérifier sa compatibilité. [Paquets ARM64](https://pypi.org/project/onnxruntime/1.26.0/#files) · [Installation Picamera2](https://www.raspberrypi.com/documentation/accessories/camera-software.html#picamera2)

```bash
uname -m
sudo apt update
sudo apt install -y --no-install-recommends python3-venv python3-numpy python3-opencv python3-picamera2
python3 -m venv --system-site-packages .venv-depth-poc
source .venv-depth-poc/bin/activate
python -m pip install --only-binary=:all: onnxruntime==1.26.0
python -c 'import cv2, numpy, onnxruntime; from picamera2 import Picamera2; print(onnxruntime.get_available_providers(), Picamera2.global_camera_info())'
python -c "from pathlib import Path; from urllib.request import urlretrieve; from depth_poc.model import MODEL_URL; p=Path('depth-models/da2_metric_hypersim_vits.onnx'); p.parent.mkdir(exist_ok=True); urlretrieve(MODEL_URL, str(p))"
```

Le venv réutilise les paquets système NumPy, OpenCV, libcamera et Picamera2. Conserver cette combinaison pour éviter les incompatibilités d'ABI. Le téléchargement est ponctuel. En cas d'échec réseau, télécharger l'export depuis un autre appareil et copier le fichier dans `depth-models/`. Le SHA-256 attendu est `beaeaeacdb66fc067fc82dd30463b255549367dc251d6cdff3db31bc3edf0750`. Les commandes suivantes tournent hors ligne. [Export épinglé](https://huggingface.co/CodeChefJeff/depth2depth-vits-hypersim/resolve/999a86e4ce69f32b993015bc44093bb5abe0d591/da2_metric_hypersim_vits.onnx) · [Guide Picamera2](https://github.com/raspberrypi/picamera2/blob/main/README.md)

## Exécution et inspection

Exécuter les commandes avec le Python du venv. Sur Windows, `python` peut être remplacé par `.\.venv-depth-poc\Scripts\python.exe`.

```bash
python -m depth_poc run --image image.jpg --size 252 --output depth-runs/fichier
python -m depth_poc run --webcam 0 --width 640 --size 252 --output depth-runs/webcam
python -m depth_poc run --picamera2 0 --width 640 --size 196 --threads 2 --output depth-runs/pi
python -m depth_poc inspect depth-runs/pi --pixel 320 240 --radius 2
```

`--width` configure la capture, tandis que `--size` règle la résolution d'inférence. `--model` permet de placer le même export ailleurs. Le dossier de sortie doit être nouveau. Les coordonnées commencent à zéro, avec `X` vers la droite et `Y` vers le bas. La médiane utilise les pixels valides de la fenêtre carrée autour du point. Avec `--radius 2`, la fenêtre fait jusqu'à 5 × 5 pixels. Sur ordinateur, omettre `--pixel` pour ouvrir la superposition avec son échelle et cliquer sur l'image. `Q` ou Échap ferme la fenêtre.

| Fichier | Contenu |
| --- | --- |
| `capture.jpg` | Image source à sa résolution d'origine, réencodée en JPEG |
| `depth.npy` | Matrice `float32` `[hauteur, largeur]` à la résolution de la source, contenant `Z` en mètres. `NaN` marque une profondeur invalide |
| `depth.png` | Carte colorisée, mise à l'échelle entre les percentiles 2 et 98 des valeurs valides |
| `overlay.png` | Carte colorisée superposée à l'image source |
| `metadata.json` | Identité et taille du modèle, convention de profondeur, résolutions largeur × hauteur, temps en secondes et pic mémoire résident en octets |

La barre `Z (m)` à droite indique la profondeur axiale estimée. Le bleu correspond aux zones proches et le rouge aux zones éloignées, selon la plage de cette capture. Les indications `<=` et `>=` marquent les valeurs regroupées aux extrémités. Les percentiles servent uniquement à l'affichage. `capture.jpg` et `depth.npy` gardent leur résolution d'origine. La barre agrandit uniquement les deux PNG.

## Benchmark et stabilité

```bash
python -m depth_poc benchmark --picamera2 0 --width 640 --sizes 196 252 350 --threads 2
python -m depth_poc benchmark --image image.jpg --sizes 196 252 350 518 --threads 2
python -m depth_poc stability --picamera2 0 --width 640 --count 3 --size 196 --threads 2
python -m depth_poc stability --image scene-1.jpg --image scene-2.jpg --image scene-3.jpg --size 252
```

Le benchmark prend une seule capture de référence pour toutes les tailles. Chaque essai lance un nouveau processus, vérifie et charge les poids, mesure le prétraitement, l'inférence et la reprojection, puis sauvegarde les images dans un dossier temporaire. `total` inclut la lecture et la sauvegarde des artefacts. `process_wall` mesure aussi le lancement du processus et son arrêt. Les deux excluent la capture initiale du processus parent. Le pic RSS couvre le processus enfant complet, bibliothèques et sorties comprises. Le processus parent, le noyau, les buffers caméra et les autres services consomment aussi de la mémoire sur le Pi.

La stabilité compare chaque carte à la première capture de la scène fixe, pixel par pixel. Le rapport donne la médiane des écarts absolus, leur percentile 95, la fraction de pixels valides en commun et signale une image d'entrée identique. Garder la caméra, la scène et la résolution fixes. Lorsque les entrées diffèrent, une faible variation indique une bonne répétabilité sans valider la précision métrique.

### Mesures PC

Un essai par taille sur une image synthétique de pièce de 640 × 480, sous Windows x86-64, Intel Core Ultra 5 250KF Plus, Python 3.12, NumPy 2.2.6 et ONNX Runtime 1.26.0 CPU, deux threads. Même modèle de 101 177 651 octets pour chaque essai.

| Entrée réelle | Chargement (s) | Prétraitement (s) | Inférence (s) | Total (s) | Processus (s) | Pic RSS (Mio) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 196 × 140 | 0,318 | 0,006 | 0,077 | 0,454 | 0,714 | 195,8 |
| 252 × 196 | 0,301 | 0,006 | 0,157 | 0,512 | 0,789 | 195,9 |
| 350 × 266 | 0,300 | 0,007 | 0,326 | 0,662 | 0,933 | 213,5 |
| 518 × 392 | 0,304 | 0,010 | 0,936 | 1,279 | 1,555 | 320,5 |

À 252 px, le même fichier rejoué donne un écart médian de 0 m. Une copie avec un faible bruit synthétique ajouté donne un écart médian d'environ 0,214 m et un percentile 95 d'environ 0,264 m. Ces chiffres décrivent le test sur fichier. Ils ne mesurent ni la stabilité d'une caméra réelle ni l'erreur par rapport à une distance de référence.

La webcam Windows a aussi produit les cinq fichiers en 640 × 480. Sur cet essai à 196 × 140, l'ouverture et la capture ont pris 28,99 s, l'inférence 0,071 s et le pic RSS a atteint 244 Mio. L'inspection du pixel central a été vérifiée sur cette capture.

## Limites et validation sur Pi

- Les 96,5 Mio de poids FP32 donnent un ordre de grandeur du modèle seul. Les buffers d'entrée, les activations et le runtime s'y ajoutent. Le benchmark sur fichier sous Windows donne un pic de 196 à 321 Mio. La consommation réelle sur le Pi reste à mesurer, avec la RAM disponible et le swap. Commencer à **196 px**, puis monter progressivement.
- La quantification est possible à partir de l'ONNX. ONNX Runtime propose la quantification dynamique des poids de certains opérateurs (`MatMul`) ou la quantification statique avec des images de calibration. Évaluer les opérateurs ARM64, le pic RAM et les écarts sur un corpus représentatif avant d'adopter une version quantifiée. Les activations peuvent rester en flottant. Ce POC utilise uniquement l'export FP32 vérifié. [Documentation ONNX Runtime](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- Une seule image ne détermine pas une échelle réelle avec certitude. L'écart au domaine Hypersim, le grand-angle, la vue plongeante, les reflets et les petits objets peuvent fausser l'estimation. Une carte peut être stable et systématiquement décalée. Comparer à quelques distances de référence dans un protocole de validation séparé, puis choisir la plus petite résolution satisfaisante.
- La capture OV5647 via Picamera2 et les performances sur Raspberry Pi 4B 1 Go attendent un essai sur le matériel cible.

Depuis la racine du dépôt, `python -m unittest -v test_depth_poc` vérifie le prétraitement, les dimensions, les pixels invalides, la sauvegarde, la comparaison et la fermeture des caméras simulées.
