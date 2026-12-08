# Anchored by 2D — segmentation 3D LiDAR guidée par des features DINOv2

Comparaison contrôlée sur nuScenes-lidarseg : **même backbone (PTv3), mêmes données, même budget**,
avec ou sans features DINOv2 gelées projetées sur les points.

| Run | Mode | Entrée du backbone |
|---|---|---|
| A | `lidar` | xyz + intensité (référence) |
| B | `concat` | + projection DINOv2 (64 d), fusion précoce |
| C | `concat_fov` + modality dropout 0.2 | + drapeau « vu par une caméra », robuste à la perte des caméras |
| C' | `gated` + modality dropout 0.2 | fusion tardive par porte apprise : `f + σ(W[f,g,fov])·g` |
| D | évaluation de B/C/C' avec caméras coupées | test de robustesse (automatique dans `evaluate.py`) |

Métriques : mIoU / IoU par classe sur **tous** les points, mIoU **dans / hors** du champ des caméras,
mIoU caméras coupées. Moyenne ± écart-type sur 3 seeds.

Protocole d'évaluation :
* checkpoint **final** (`last.pt`, budget fixe) : pas de sélection sur val (nuScenes-mini n'a pas de
  test séparé) ; le mIoU de `best.pt` est rapporté à part, marqué « biaisé » ;
* mIoU moyenné sur les **classes présentes dans la vérité terrain** val, identiques pour tous les runs ;
* gain vs LiDAR seul avec **IC 95 % par bootstrap apparié** sur les nuages val (2 scènes : optimiste) ;
* test d'**occlusion** (z-buffer, `data.occlusion`) : un point caché à la caméra ne reçoit pas ses
  features DINOv2 (le LiDAR, sur le toit, voit le sol derrière les voitures, pas la caméra).

## Structure

```
anchored2d/
  nuscenes.py   lecteur nuScenes minimal (sans devkit), 16 classes, projection LiDAR→caméra
  dino.py       extracteur DINOv2 gelé (torch.hub | Hugging Face)
  dataset.py    cache → augmentations, features DINOv2 par point (bilinéaire), voxelisation 5 cm
  model.py      FusionSegmentor : PTv3 ou MLP + les 4 modes de fusion
  metrics.py    CE + Lovász, matrice de confusion, IoU
  engine.py     construction modèle/loaders, évaluation (pleine résolution, in/out FOV)
tools/
  preprocess.py       étape 1 : cache .npz (nuage, labels, cartes DINOv2, projection)
  viz_dino_pca.py     figure 1 : ACP des features DINOv2 sur l'image et le nuage
  make_figures.py     tableau + figures de la présentation
  make_fake_nuscenes.py  faux jeu de données pour le smoke test
train.py  evaluate.py
scripts/  setup_server.sh  check_env.sh  smoke_test.sh  run_all.sh
configs/default.yaml
```

## Mise en route sur le serveur (VS Code Remote-SSH)

1. Dans VS Code : extension **Remote - SSH** → `Remote-SSH: Connect to Host…` → ton serveur.
2. Copie le dossier `anchored2d/` sur le serveur (glisser-déposer dans l'explorateur VS Code, ou
   `scp -r anchored2d user@serveur:~/`), puis `File → Open Folder` sur `~/anchored2d`.
3. Terminal VS Code (il s'ouvre **sur le serveur**) :
   ```bash
   bash scripts/setup_server.sh          # venv + torch CUDA + PTv3, puis check_env
   source .venv/bin/activate
   bash scripts/smoke_test.sh            # ~2 min, valide tout le pipeline sur des données factices
   ```
   Sélectionne l'interpréteur `.venv/bin/python` (Ctrl+Shift+P → Python: Select Interpreter).

### Données (nuScenes-mini + lidarseg-mini)

Sur https://www.nuscenes.org/nuscenes#download (compte gratuit) : **Mini** (`v1.0-mini.tgz`, ~4 Go)
et **nuScenes-lidarseg → Mini** (`nuScenes-lidarseg-mini-v1.0.tar.bz2`). Décompresse les deux dans le
même dossier :
```bash
mkdir -p /data/nuscenes && cd /data/nuscenes      # ou ~/data/nuscenes si pas de droits sur /data
tar -xzf v1.0-mini.tgz && tar -xjf nuScenes-lidarseg-mini-v1.0.tar.bz2
ls   # → maps  samples  sweeps  v1.0-mini (avec lidarseg.json dedans)  lidarseg
```

### Lancer tout (dans tmux, pour survivre à la déconnexion SSH)
```bash
tmux new -s a2d
source .venv/bin/activate
bash scripts/run_forever.sh   # relance run_all.sh jusqu'au bout (processus tués de l'extérieur), log dans run_all.log
# (ou une seule passe : bash scripts/run_all.sh 2>&1 | tee -a run_all.log ; NUSC=… pour un autre dossier)
# Ctrl+B puis D pour détacher ; plus tard : tmux attach -t a2d
```
Les résultats arrivent dans `figures/results.md` et `figures/*.png`, mis à jour après chaque run.

### Commandes à la main
```bash
python tools/preprocess.py            # data.nusc_root = ~/data/nuscenes (mini) par défaut
python train.py    --set model.mode=concat_fov model.modality_dropout=0.2 train.seed=0
python evaluate.py --run runs/ptv3_concat_fov_md0.2_s0
python tools/make_figures.py
python tools/viz_dino_pca.py --index 0
```
Toute clé de `configs/default.yaml` se surcharge avec `--set clé.sous_clé=valeur`.

## Budget temps (A40 24 Go, nuScenes-mini : 323 échantillons train / 81 val)

| Étape | Durée estimée |
|---|---|
| Prétraitement DINOv2 ViT-S/14 | 5–10 min (cache ~3,5 Go) |
| Sonde MLP ×2 | ~5 min |
| 1 run PTv3, 50 epochs + éval | ~30–45 min |
| 4 variantes × 3 seeds | ~6–9 h → à lancer la nuit, seed 0 d'abord |

## Dépannage

| Symptôme | Solution |
|---|---|
| `CUDA out of memory` | `--set train.batch_size=2` (ou `data.grid_size=0.1`) |
| Erreur Triton / kernel PTv3 | `export PTV3_CONV_BACKEND=torch PTV3_ATTENTION_BACKEND=sdpa PTV3_LAYER_NORM_BACKEND=torch` |
| `torch.hub` bloqué (pas d'accès GitHub) | `--set dino.backend=hf` (Hugging Face) |
| Perte NaN | `--set train.amp=false` ou `train.lr=0.001` |
| Workers qui plantent / RAM | `--set data.num_workers=2` |
| `Killed` (SIGKILL externe, serveur partagé) | rien à faire : `train.py` reprend depuis `last.pt`, `run_forever.sh` relance |
| `lidarseg.json manquant` | lidarseg-mini pas décompressé dans le même dossier que v1.0-mini |

## Ce qu'on peut défendre (et ce qu'on ne prétend pas)

* **Prétention** : à protocole identique, les features DINOv2 projetées améliorent la segmentation
  LiDAR, surtout là où les caméras voient et pour les petites classes ; le drapeau FOV + modality
  dropout évite l'effondrement quand les caméras manquent.
* **Pas de prétention SOTA** : nuScenes-mini (10 scènes), budget court ; les chiffres absolus sont
  plus bas que les papiers entraînés sur trainval complet.
* **Questions attendues** : pourquoi DINOv2 gelé (coût, généralisation, isole l'effet) ; points hors
  champ (mode `concat_fov`, métrique out-FOV) ; erreurs de calibration/synchronisation (projection
  ego-pose au temps de chaque caméra, comme le devkit) ; « juste plus de paramètres ? » (46,16 M
  paramètres pour `lidar`, 46,44 M pour `concat_fov` (+0,6 %), 46,20 M pour `gated` (+0,08 %) ; la sonde MLP montre le même effet sans contexte
  spatial) ; variance (3 seeds, écart-type reporté).
