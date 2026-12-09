# Anchored by 2D — LiDAR semantic segmentation guided by frozen DINOv2 features

**Does a frozen 2D foundation model help a 3D LiDAR segmentation network?**
This project answers that with a controlled study on nuScenes-lidarseg: same backbone
(Point Transformer V3, trained from scratch), same data, same training budget, with and without
frozen DINOv2 image features projected onto the LiDAR points.

![Qualitative result](assets/qualitative.png)
<sub>One validation frame (85-scene setting), bird's-eye view. Left to right: ground truth, LiDAR-only
PTv3, PTv3 + DINOv2 + FOV flag, and the points the fusion fixed (green) or broke (red).</sub>

## Key results

| | LiDAR only | + DINOv2 (fusion) | Gain [95% CI] |
|---|---|---|---|
| nuScenes-mini (8 train / 2 val scenes), 3 seeds | 48.9 ± 0.9 | 60.2 ± 0.7 | **+11.3** [+9.8, +12.7] |
| 85 train / 25 val scenes (official trainval splits), 3 seeds | 56.9 ± 0.2 | 65.9 ± 1.9 | **+8.7** [+6.3, +11.7] (scene-level) |

<sub>val mIoU (%), final checkpoint, mean ± std over seeds. Fusion = `concat_fov` with modality dropout 0.2.</sub>

- **+9 to +11 mIoU from frozen 2D features.** The gain holds when training data grows 10×.
  It shrinks a little but stays well above zero, with CIs computed over 25 held-out scenes.
- **The gain comes from small and rare classes:** motorcycle +35, traffic cone +24, bicycle +23,
  bus +17 IoU points.
- **Cameras matter most far away.** With 85 scenes, fusion adds +4.8 mIoU within 20 m but
  **+14.3 at 20–40 m and +13.3 beyond 40 m**, where LiDAR returns are sparse.
- **It stays robust when the cameras fail.** A camera-visibility flag plus modality dropout keeps the
  model close to LiDAR-only performance even with all cameras off. Naive fusion collapses
  (61 → 18 mIoU).
- **It isn't just extra parameters:** 46.44 M vs 46.16 M parameters (+0.6%).

<table>
<tr>
<td><img src="assets/gain_vs_distance_85.png" alt="Gain vs distance"></td>
<td><img src="assets/per_class_gain_85.png" alt="Per-class gain"></td>
</tr>
<tr>
<td><sub>The fusion gain grows with distance (85 scenes, 3 seeds).</sub></td>
<td><sub>Per-class IoU gain over LiDAR-only (85 scenes, 3 seeds).</sub></td>
</tr>
</table>

## Method

![DINOv2 features projected on LiDAR](assets/dino_pca.png)
<sub>(a) PCA of frozen DINOv2 ViT-S/14 features at the projected LiDAR points; (b) the same features
carried onto the point cloud; (c) ground truth. The 2D features already separate road, sidewalk,
vegetation and buildings.</sub>

1. **2D features.** Each of the 6 cameras goes through a frozen DINOv2 ViT-S/14 encoder.
2. **Projection.** Every LiDAR point is projected into each camera, using the ego pose at each
   camera's timestamp, as in the nuScenes devkit. Its feature is bilinearly sampled from the patch grid.
3. **Occlusion check.** A z-buffer check drops features for points that the camera can't actually see.
   The roof-mounted LiDAR sees the ground behind cars; the cameras don't.
4. **Fusion into PTv3.** The features are reduced to 64 dimensions and fused into the PTv3 input,
   using one of four fusion modes:

| Variant | Mode | Backbone input |
|---|---|---|
| A | `lidar` | xyz + intensity (baseline) |
| B | `concat` | + projected DINOv2 features (early fusion) |
| C | `concat_fov` + modality dropout | + "seen by a camera" flag; all cameras randomly dropped in training |
| C' | `gated` + modality dropout | late fusion with a learned gate: `f + σ(W[f,g,fov])·g` |

![Variants on nuScenes-mini](assets/miou_variants_mini.png)

### Accuracy vs. robustness: modality dropout

<img src="assets/modality_dropout_sweep.png" width="480" alt="Modality dropout sweep">

Training with probability *p* of dropping all cameras trades a little accuracy for robustness.

| p | Cameras on | Cameras off | Δ off vs LiDAR-only [95% CI] |
|---|---|---|---|
| 0.0 | 61.4 | 18.3 | −29.8 [−31.3, −28.2] |
| 0.2 | 59.9 | 43.1 | −5.0 [−6.4, −3.7] |
| 0.5 | 58.2 | 47.9 | **−0.2** [−1.2, +0.9] |

<sub>nuScenes-mini, seed 0. At p = 0.5 the fused model loses nothing compared with LiDAR-only when the cameras are off.</sub>

## Evaluation protocol

These choices are meant to keep the comparison honest:

- **Fixed-budget final checkpoint (`last.pt`)**, with no model selection on val. The best-on-val
  checkpoint is reported separately and flagged as biased.
- **mIoU over the classes present in the val ground truth.** The class set is the same for every run.
- **Paired bootstrap 95% CIs** on the gain over LiDAR-only. They resample val frames, and also
  resample whole scenes when there are enough of them (25 in the scale experiment).
- **3 seeds per configuration.** The tables report mean ± std.
- **Breakdowns:**
  - inside vs. outside the camera field of view,
  - by distance (0–20 / 20–40 / >40 m),
  - with all cameras turned off at test time.
- **Data scale.** The 85/25 scenes are drawn with a fixed seed from the **official**
  nuScenes train/val splits, so train and val scenes never mix. The scene lists are in
  `configs/splits_scale_85_25.json`.

**Scope.** This is not a state-of-the-art claim: the models are trained from scratch on a small subset
with a short budget. The point is a clean, controlled measurement of what frozen 2D features add.

## Repository layout

```
anchored2d/
  nuscenes.py   minimal nuScenes reader (no devkit), 16 classes, LiDAR→camera projection, z-buffer
  dino.py       frozen DINOv2 extractor (torch.hub or Hugging Face)
  dataset.py    cache → augmentations, per-point DINOv2 sampling, 5 cm voxelisation
  model.py      FusionSegmentor: PTv3 or MLP probe, 4 fusion modes
  metrics.py    CE + Lovász loss, confusion matrix, IoU
  engine.py     model/loader builders; full-resolution eval (FOV, distance bins, per-frame confusions)
tools/
  preprocess.py        DINOv2 feature cache (.npz per frame), locked and atomic
  make_figures.py      tables, bootstrap CIs and figures
  compare_scale.py     mini vs 85-scene comparison table
  fig_md_sweep.py      modality-dropout sweep figure
  make_scale_splits.py 85/25 scene subset from the official splits
  viz_dino_pca.py      DINOv2 PCA figure
train.py  evaluate.py
scripts/  setup, smoke test, experiment pipelines (resumable, self-restarting)
configs/default.yaml
assets/   figures shown in this README
```

## Reproduce

```bash
bash scripts/setup_server.sh && source .venv/bin/activate   # venv, PyTorch (CUDA), PTv3
bash scripts/smoke_test.sh                                   # ~2 min end-to-end on synthetic data

# nuScenes-mini + lidarseg-mini extracted into one folder (default ~/data/nuscenes)
python tools/preprocess.py
python train.py    --set model.mode=concat_fov model.modality_dropout=0.2 train.seed=0
python evaluate.py --run runs/ptv3_concat_fov_md0.2_s0
python tools/make_figures.py
```

Any key in `configs/default.yaml` can be overridden with `--set key.sub=value`.

The full study runs unattended in `tmux`. It resumes from `last.pt` after interruptions and
restarts itself:

```bash
bash scripts/run_forever.sh scripts/run_all.sh  run_all.log    # mini: 4 variants × 3 seeds + MLP probes
bash scripts/run_forever.sh scripts/run_next.sh run_next.log   # distance bins, dropout sweep, 85-scene runs
bash scripts/run_forever.sh scripts/run_seeds.sh run_seeds.log # extra seeds for the 85-scene runs
```

**Compute.** Everything ran on a single shared NVIDIA A40 (24 GB) at batch size 4:

| Run | Time |
|---|---|
| One PTv3 run on mini (50 epochs) | ~35 min |
| One run on 85 scenes (25 epochs, 3,418 frames) | ~2.5 h |
| DINOv2 cache for 4,418 frames | 38 GB |

**Implementation notes:**
- PTv3 comes from the `point-transformer-v3` package and needs torch ≥ 2.10.
- The backbone blocks use the Pointcept learning-rate recipe: 0.1× LR on the blocks, OneCycle
  schedule. Without it, training from scratch was unstable.
