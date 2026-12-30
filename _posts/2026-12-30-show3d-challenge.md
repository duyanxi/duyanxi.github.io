---
layout: post
title: "SHOW3D Challenge (HANDS@ECCV 2026): Stereo-Temporal 3D Hand-Object Interaction Field"
date: 2026-12-30 12:00:00 +0800
tags:
  - 3D Vision
  - Embodied AI
  - Project Notes
summary: Technical notes on our 7th-place solution for dense 3D hand-object interaction-field estimation from egocentric stereo views, combining epipolar DINOv2 fusion, joint-anchored ROI decoding, CAD surface priors, and stereo object-center refinement.
---

In the [HANDS@ECCV 2026 SHOW3D Challenge](https://www.codabench.org/competitions/17756/#/results-tab), our team achieved **7th place** on dense 3D hand-object interaction-field estimation from egocentric Quest 3 stereo views. We have recently cleaned up and open-sourced the core codebase at [duyanxi/interfield_challenge](https://github.com/duyanxi/interfield_challenge). This post summarizes the task formulation, our two-stage **Stereo-InterField** architecture, and several engineering lessons from training and validation.

<figure>
  <img src="/assets/homepage/show3d-teaser.jpg" alt="Qualitative visualization of 3D hand-object interaction fields on SHOW3D">
  <figcaption>Predicted 3D hand-object interaction fields from egocentric Quest 3 views on SHOW3D.</figcaption>
</figure>

## Problem Formulation

Given synchronized egocentric stereo RGB frames $(I_0, I_1)$ from Quest 3 headsets together with camera calibration, the goal is to predict, for each visible hand $h \in \{\text{left}, \text{right}\}$, a dense 3D interaction vector field $\mathbf{F}_h \in \mathbb{R}^{21 \times 3}$ where each joint vector points from the 3D hand joint to the nearest surface point on the manipulated object:

$$
\mathbf{f}_{h, j} = \arg\min_{\mathbf{p} \in \mathcal{S}_{\text{obj}}} \|\mathbf{p} - \mathbf{j}_{h, j}\|_2 - \mathbf{j}_{h, j}, \quad j \in \{1, \dots, 21\}.
$$

We train in the `headset0` camera frame normalized by $s = 100\,\text{mm}$ and rotate predictions back into world coordinates at inference time using the calibrated camera rotation $\mathbf{R}_{\text{world} \leftarrow \text{cam}}$:

$$
\hat{\mathbf{F}}^{\text{world}}_h = s \cdot \hat{\mathbf{F}}^{\text{cam}}_h \mathbf{R}_{\text{world} \leftarrow \text{cam}}^\top.
$$

## Two-Stage Architecture

### Stage 1: Stereo-InterField V2

Rather than regressing fields directly from a single pooled monocular representation, **Stereo-InterField V2** aligns visual evidence, stereo geometry, temporal context, and object shape priors around all 42 hand joints:

| Component | Design Choice | Motivation |
|---|---|---|
| Visual backbone | Shared `dinov2_vits14_reg` on letterboxed `384×480` stereo RGB | Preserves aspect ratio and fine hand-object contact detail |
| Cross-view fusion | Epipolar Cross-View Attention (8 samples per patch along calibrated epipolar lines) | Exploits known stereo calibration $(\mathbf{K}_0, \mathbf{K}_1, \mathbf{T}_{1 \leftarrow 0})$ without dense depth |
| Joint-level decoding | 42 per-joint queries + stereo $3 \times 3$ Joint ROI sampling + MANO & action/object conditioning | Focuses high-resolution spatial tokens around every projected joint |
| Temporal fusion | Residual Transformer over $[t-1, t, t+1]$ at 5 FPS cadence (`stride=12` at 60 FPS) | Matches official 5 FPS evaluation cadence while stabilizing occluded frames |
| Shape prior | Differentiable 6D object pose head + sampled CAD point bank + learned per-joint blend gate | Constrains predicted endpoints toward valid object geometry |

The final V2 prediction blends direct regression with the CAD nearest-surface prior through a learned sigmoid gate $g_{h,j} \in (0, 1)$ initialized near $0.12$:

$$
\hat{\mathbf{f}}_{h,j}^{\text{V2}} = \hat{\mathbf{f}}_{h,j}^{\text{direct}} + g_{h,j}\left(\hat{\mathbf{f}}_{h,j}^{\text{CAD}} - \hat{\mathbf{f}}_{h,j}^{\text{direct}}\right).
$$

### Stage 2: Stereo-InterField V3 (Stereo Object-Center Refinement)

To further improve object localization without destabilizing the converged V2 weights, **Stereo-InterField V3** freezes the full V2 model and adds a lightweight stereo object-center head:

1. Predicts an object-conditioned 2D center heatmap over DINO patch tokens in each stereo view.
2. Triangulates a metric 3D object center from the two expected 2D centers (kept detached from backprop to prevent near-parallel-ray gradient spikes under AMP).
3. Refines the V2 3D object translation and predicts a zero-initialized, bounded per-joint field residual ($\|\Delta \mathbf{f}_{h,j}\|_\infty \le 10\,\text{mm}$):

$$
\hat{\mathbf{f}}_{h,j}^{\text{V3}} = \hat{\mathbf{f}}_{h,j}^{\text{V2}} + \Delta \mathbf{f}_{h,j}.
$$

Because the residual head is zero-initialized, training starts identically from the V2 checkpoint and monotonically refines predictions under joint 2D heatmap KL, 3D center Smooth-L1, stereo reprojection, and interaction-field ADE supervision.

## Practical Engineering Notes

- **FP32 geometry under AMP**: Matrix inversions in fundamental-matrix computation and stereo triangulation stay explicitly inside `torch.autocast(..., enabled=False)`. Combined with non-finite gradient guards, this eliminated rare FP16 overflows on long full-dataset runs.
- **Strict subject-disjoint validation**: When evaluating generalization on held-out subjects (`XYZ109`, `LYA722`), it is easy to accidentally leak subjects through a shared YOLO hand detector or warm-start checkpoint. We added `--strict-clean-val` with JSON provenance files so every upstream artifact is automatically audited before training begins.
- **Unified V2/V3 interface**: In the open-source release, training and inference are consolidated into a single package:

```bash
# Train V2 (all subjects) and refine with V3
MODE=full bash scripts/train_v2.sh
MODE=full BASE_CHECKPOINT=checkpoints/interfield_v2_full.epoch10.pt bash scripts/train_v3.sh

# Run test inference, validate 100% hand coverage, and zip for Codabench
CHECKPOINT=checkpoints/interfield_v3_full.epoch02.pt bash scripts/evaluate.sh
```

## Resources

- **Code**: [github.com/duyanxi/interfield_challenge](https://github.com/duyanxi/interfield_challenge)
- **Leaderboard**: [HANDS@ECCV 2026 SHOW3D Challenge](https://www.codabench.org/competitions/17756/#/results-tab)
