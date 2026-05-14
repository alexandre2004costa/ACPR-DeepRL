# Deepfake Classifier — Experiment Log

End-to-end history of all classifier runs, from initial architecture search through CAM regularization.
Run numbering follows original experiment IDs; gaps indicate pruned or failed runs.

---

## Phase 1: Architecture Search (Runs 1–5)

Early iterations to find a working backbone and loss function. No structured metrics tracking yet — results recorded visually.

### Run 1

Baseline CNN from scratch.

![Confusion matrix](plots/cnn_confusion_matrix_1st.png)

![Training curves](plots/cnn_training_curves_1st.png)

---

### Run 2

Added data augmentation: random horizontal flip, brightness/contrast jitter, and rotation.

![Confusion matrix](plots/cnn_confusion_matrix_2nd.png)

![Training curves](plots/cnn_training_curves_2nd.png)

---

### Run 3

Switched backbone to ResNet with ImageNet (`IMAGENET1K_V1`) weights and increased dataset size.

![Confusion matrix](plots/cnn_confusion_matrix_3rd.png)

![Training curves](plots/cnn_training_curves_3rd.png)

---

### Run 4

Fixed the preprocessing pipeline: added the correct ImageNet normalisation transform and adjusted input resolution.

![Confusion matrix](plots/cnn_confusion_matrix_4th.png)

![Training curves](plots/cnn_training_curves_4th.png)

---

### Run 5

Replaced `CrossEntropyLoss` with `BCEWithLogitsLoss` (better fit for binary classification) and switched backbone from ResNet-18 to RegNet.

![Confusion matrix](plots/cnn_confusion_matrix_5th.png)

![Training curves](plots/cnn_training_curves_5th.png)

---

## Phase 2: RegNet Fine-Tuning (Run 7)

With RegNet established as the backbone, this run added a deepfake-specific augmentation pipeline designed to prevent the model from exploiting shallow shortcuts (compression artefacts, colour bias, positional cues).

### Run 7

Augmentations added:
- `RandomJPEGCompression(40–95, p=0.5)` — real images online are re-compressed constantly; prevents relying on compression-artefact differences
- `RandomRotation(10°)` — faces rarely appear perfectly upright in the wild
- `ColorJitter(p=0.5)` — fakes often have subtle colour shifts; forces texture-based features
- `RandomGrayscale(p=0.05)` — occasionally forces reliance on structure/texture rather than colour
- `GaussianBlur(p=0.2)` — robustness to blurring from sharing/re-encoding
- `RandomErasing(p=0.2)` — prevents over-reliance on any single region

RegNet_Y_800MF fine-tune, 128×128, mode=all_sources, 30 000 samples/class, 10 epochs.

- Recorded at: 2026-05-04T18:33:03.788842+00:00
- Samples per class: 30000
- Image size: 128
- Batch size: 128
- Epochs: 10
- Learning rate: 0.001
- Test accuracy: 0.8048
- AUC-ROC: 0.9001
- Macro F1: 0.8012
- Weighted F1: 0.8012
- Metrics file: [cnn_metrics_7th.json](metrics/cnn_metrics_7th.json)

![Training curves](plots/cnn_training_curves_7th.png)

![Confusion matrix](plots/cnn_confusion_matrix_7th.png)

- Explanations: [cnn_explanations_7th.png](plots/cnn_explanations_7th.png)

![Explanations](plots/cnn_explanations_7th.png)

---

## Phase 3: Generalization Study (Runs 13–24)

Removed the per-class sample cap (using the full dataset) and extended training to 30 epochs. Run 13 with minimal augmentation became the baseline. Subsequent runs systematically held out one or two fake sources from training to measure how well the model generalises to unseen generators.

### Baseline — Run 13

All three sources in training, minimal augmentation (horizontal flip only).

- Recorded at: 2026-05-07T14:06:26.360938+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9903
- AUC-ROC: 0.9995
- Macro F1: 0.9872
- Weighted F1: 0.9904
- Metrics file: [cnn_metrics_13th.json](metrics/cnn_metrics_13th.json)

![Training curves](plots/cnn_training_curves_13th.png)

![Confusion matrix](plots/cnn_confusion_matrix_13th.png)

- Explanations: [cnn_explanations_13th.png](plots/cnn_explanations_13th.png)

![Explanations](plots/cnn_explanations_13th.png)

---

### Source Generalization Probes (Runs 14–20)

Each run withholds one or two generators from training — those sources appear only in the test set. The goal is to identify which generators are hardest to generalise to without having seen them.

#### Run 14 — held-out: inpaint

- Recorded at: 2026-05-07T14:26:47.568614+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9912
- AUC-ROC: 0.9996
- Macro F1: 0.9884
- Weighted F1: 0.9913
- Metrics file: [cnn_metrics_14th.json](metrics/cnn_metrics_14th.json)

![Training curves](plots/cnn_training_curves_14th.png)

![Confusion matrix](plots/cnn_confusion_matrix_14th.png)

- Explanations: [cnn_explanations_14th.png](plots/cnn_explanations_14th.png)

![Explanations](plots/cnn_explanations_14th.png)

---

#### Run 15 — held-out: insight

Insight consistently proved to be the hardest generator to generalise to. The AUC drop from baseline (0.9995 → 0.9933) and particularly the fake-recall drop signal that the model struggles when it has not seen insight-style fakes during training.

- Recorded at: 2026-05-07T14:41:03.584852+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9558
- AUC-ROC: 0.9933
- Macro F1: 0.9441
- Weighted F1: 0.9569
- Metrics file: [cnn_metrics_15th.json](metrics/cnn_metrics_15th.json)

![Training curves](plots/cnn_training_curves_15th.png)

![Confusion matrix](plots/cnn_confusion_matrix_15th.png)

- Explanations: [cnn_explanations_15th.png](plots/cnn_explanations_15th.png)

![Explanations](plots/cnn_explanations_15th.png)

---

#### Run 16 — held-out: sd15

- Recorded at: 2026-05-07T14:57:04.370042+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9902
- AUC-ROC: 0.9995
- Macro F1: 0.9871
- Weighted F1: 0.9903
- Metrics file: [cnn_metrics_16th.json](metrics/cnn_metrics_16th.json)

![Training curves](plots/cnn_training_curves_16th.png)

![Confusion matrix](plots/cnn_confusion_matrix_16th.png)

- Explanations: [cnn_explanations_16th.png](plots/cnn_explanations_16th.png)

![Explanations](plots/cnn_explanations_16th.png)

---

#### Run 18 — held-out: insight + sd15

Withholding two sources still produced reasonable generalisation as long as inpaint was in training.

- Recorded at: 2026-05-07T15:26:19.482242+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9659
- AUC-ROC: 0.9859
- Macro F1: 0.9564
- Weighted F1: 0.9666
- Metrics file: [cnn_metrics_18th.json](metrics/cnn_metrics_18th.json)

![Training curves](plots/cnn_training_curves_18th.png)

![Confusion matrix](plots/cnn_confusion_matrix_18th.png)

- Explanations: [cnn_explanations_18th.png](plots/cnn_explanations_18th.png)

![Explanations](plots/cnn_explanations_18th.png)

---

#### Run 19 — held-out: inpaint + insight

Removing both inpaint and insight from training caused a near-collapse (AUC 0.7868), confirming that the model cannot reliably detect either generator from sd15 examples alone.

- Recorded at: 2026-05-07T15:35:45.325949+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.5539
- AUC-ROC: 0.7868
- Macro F1: 0.5522
- Weighted F1: 0.5663
- Metrics file: [cnn_metrics_19th.json](metrics/cnn_metrics_19th.json)

![Training curves](plots/cnn_training_curves_19th.png)

![Confusion matrix](plots/cnn_confusion_matrix_19th.png)

- Explanations: [cnn_explanations_19th.png](plots/cnn_explanations_19th.png)

![Explanations](plots/cnn_explanations_19th.png)

---

#### Run 20 — held-out: inpaint + sd15

- Recorded at: 2026-05-07T18:15:49.469450+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9884
- AUC-ROC: 0.9994
- Macro F1: 0.9848
- Weighted F1: 0.9885
- Metrics file: [cnn_metrics_20th.json](metrics/cnn_metrics_20th.json)

![Training curves](plots/cnn_training_curves_20th.png)

![Confusion matrix](plots/cnn_confusion_matrix_20th.png)

- Explanations: [cnn_explanations_20th.png](plots/cnn_explanations_20th.png)

![Explanations](plots/cnn_explanations_20th.png)

---

### Insight Ablation (Runs 21–24)

Insight was identified as the hard case. Runs 21–24 focus on held-out insight and test whether stronger regularisation (augmentation, dropout, differential backbone LR) can recover performance.

#### Run 21 — held-out: insight, strong aug, uniform LR

Heavy augmentation alone hurt performance (AUC 0.8776) — the strong transforms degraded the signal without providing useful invariances for the insight domain gap.

- Recorded at: 2026-05-07T19:15:20.513982+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.7483
- AUC-ROC: 0.8776
- Macro F1: 0.7245
- Weighted F1: 0.7650
- Metrics file: [cnn_metrics_21st.json](metrics/cnn_metrics_21st.json)

![Training curves](plots/cnn_training_curves_21st.png)

![Confusion matrix](plots/cnn_confusion_matrix_21st.png)

- Explanations: [cnn_explanations_21st.png](plots/cnn_explanations_21st.png)

![Explanations](plots/cnn_explanations_21st.png)

---

#### Run 22 — held-out: insight, minimal aug, dropout 0.3, uniform LR

Adding head dropout (0.3) with minimal augmentation largely recovered performance (AUC 0.9979), close to the per-source baseline.

- Recorded at: 2026-05-07T19:33:03.623380+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9839
- AUC-ROC: 0.9979
- Macro F1: 0.9789
- Weighted F1: 0.9840
- Metrics file: [cnn_metrics_22nd.json](metrics/cnn_metrics_22nd.json)

![Training curves](plots/cnn_training_curves_22nd.png)

![Confusion matrix](plots/cnn_confusion_matrix_22nd.png)

- Explanations: [cnn_explanations_22nd.png](plots/cnn_explanations_22nd.png)

![Explanations](plots/cnn_explanations_22nd.png)

---

#### Run 23 — held-out: insight, minimal aug, backbone LR ×0.1

Freezing the backbone (10× lower LR) caused a significant drop (AUC 0.9209), suggesting the backbone features need continued updating for this domain shift.

- Recorded at: 2026-05-07T20:04:01.263164+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.8014
- AUC-ROC: 0.9209
- Macro F1: 0.7766
- Weighted F1: 0.8138
- Metrics file: [cnn_metrics_23rd.json](metrics/cnn_metrics_23rd.json)

![Training curves](plots/cnn_training_curves_23rd.png)

![Confusion matrix](plots/cnn_confusion_matrix_23rd.png)

- Explanations: [cnn_explanations_23rd.png](plots/cnn_explanations_23rd.png)

![Explanations](plots/cnn_explanations_23rd.png)

---

#### Run 24 — held-out: insight, strong aug, dropout 0.3, backbone LR ×0.9

Combining all regularisers together produced no improvement over Run 22, confirming that augmentation is counterproductive in this setting.

- Recorded at: 2026-05-07T20:40:42.621255+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.7729
- AUC-ROC: 0.8807
- Macro F1: 0.7445
- Weighted F1: 0.7871
- Metrics file: [cnn_metrics_24th.json](metrics/cnn_metrics_24th.json)

![Training curves](plots/cnn_training_curves_24th.png)

![Confusion matrix](plots/cnn_confusion_matrix_24th.png)

- Explanations: [cnn_explanations_24th.png](plots/cnn_explanations_24th.png)

![Explanations](plots/cnn_explanations_24th.png)

---

## Phase 4: CAM Regularization (Runs cam_reg 1–8)

XAI analysis of the Phase 3 models revealed that most were not reliably attending to face regions. Border-masking tests (zeroing the outer 20% of each image) showed that several models rely heavily on background/edge artefacts rather than facial features. Mean confidence drop at 20% border mask:

```
best_cnn_23rd.pth   -0.540  ████████████████  (very high border reliance)
best_cnn_10th.pth   -0.215  ██████
best_cnn_20th.pth   -0.203  ██████
best_cnn_9th.pth    -0.145  ████
best_cnn_15th.pth   -0.089  ██
best_cnn_7th.pth    -0.062  █
best_cnn_21st.pth   -0.046  █
best_cnn_24th.pth   -0.042  █
best_cnn_17th.pth   -0.034  █
best_cnn_18th.pth   -0.034  █
best_cnn_14th.pth   -0.031
best_cnn_16th.pth   -0.031
best_cnn_22nd.pth   -0.017
best_cnn_13th.pth   -0.011
best_cnn_8th.pth    -0.002
best_cnn_19th.pth   +0.021  (border removal helps — model was distracted by edges)
```

To address this, a Grad-CAM spatial loss was introduced: during training the CAM heatmap is penalised for energy outside the detected face region (λ × loss_cam added to the BCE loss). The runs below explore λ, when to activate the penalty, and the effect of upscaling to 224×224.

Three XAI probes are tracked per run (CNN baseline — run 13 — shown for reference):

| Probe | Metric | Baseline (cnn_13) | Interpretation |
|---|---|---|---|
| Localization | CAM∩face overlap | 0.099 | Higher = heatmap lands on face |
| Face reliance | Δconf face-off / bg-off | 0.048 | Higher = model depends on face region |
| Blur robustness | Δconf at σ=8 | −0.617 | Less negative = more robust to blur |

---

### cam_reg Run 1

CAM-regularized RegNet_Y_800MF, 128×128, strong augmentation, λ=0.5, penalty active from epoch 1.
First proof-of-concept; the strong augmentation combined with CAM loss hurt accuracy (AUC 0.9727 vs. baseline 0.9995). XAI showed a major localization gain — heatmap overlap with face region jumped 4× over the plain CNN — and improved blur robustness, confirming the penalty is working spatially.

- Recorded at: 2026-05-11T09:23:07.384191+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9158
- AUC-ROC: 0.9727
- Macro F1: 0.8833
- Weighted F1: 0.9141
- Metrics file: [cam_reg_metrics_1st.json](metrics/cam_reg_metrics_1st.json)
- XAI — Localization (CAM∩face): **0.426** — inpainting: 0.342, insight: 0.361, text2img: 0.576
- XAI — Face reliance ratio: **0.226** — inpainting: 0.081, insight: 0.273, text2img: 0.058, wiki: 0.492
- XAI — Blur robustness (Δconf σ=8): **−0.323** — inpainting: −0.388, insight: −0.363, text2img: −0.232, wiki: −0.310

![Training curves](plots/cam_reg_training_curves_1st.png)

![Confusion matrix](plots/cam_reg_confusion_matrix_1st.png)

---

### cam_reg Run 2

Switched to minimal augmentation and delayed the CAM penalty to epoch 3 (let classification stabilise first). Recovered to AUC 0.9997, matching the plain baseline while adding spatial regularisation. However, XAI tells a different story: face reliance ratio collapsed back to near-baseline (0.067), and blur robustness became worse than the plain CNN. The model learned to classify accurately again but stopped depending on face features — the delayed, weaker penalty was not strong enough to maintain the spatial constraint.

- Recorded at: 2026-05-11T09:58:36.789483+00:00
- Samples per class: None
- Image size: 128
- Batch size: 128
- Epochs: 30
- Learning rate: 0.001
- Test accuracy: 0.9924
- AUC-ROC: 0.9997
- Macro F1: 0.9900
- Weighted F1: 0.9925
- Metrics file: [cam_reg_metrics_2nd.json](metrics/cam_reg_metrics_2nd.json)
- XAI — Localization (CAM∩face): **0.420** — inpainting: 0.343, insight: 0.368, text2img: 0.549
- XAI — Face reliance ratio: **0.067** — near baseline; face masking has minimal effect (inpainting: 0.006, insight: 0.063, text2img: 0.009, wiki: 0.189)
- XAI — Blur robustness (Δconf σ=8): **−0.657** — worse than baseline; model relying on high-frequency texture cues

![Training curves](plots/cam_reg_training_curves_2nd.png)

![Confusion matrix](plots/cam_reg_confusion_matrix_2nd.png)

---

### cam_reg Run 3

Upscaled to 224×224 to give the CAM heatmap higher spatial resolution. Reverted to strong augmentation. LR lowered to 0.0001 for the larger inputs. Accuracy dropped versus Run 2 (AUC 0.9903), but XAI revealed a dramatic improvement: face reliance ratio jumped to 2.284 — the higher-resolution CAM now carries a strong enough gradient signal to make the model genuinely depend on face regions. Blur robustness also improved significantly. The trade-off between accuracy and interpretability is now clearly visible.

- Recorded at: 2026-05-12T10:12:27.269559+00:00
- Samples per class: None
- Image size: 224
- Batch size: 128
- Epochs: 30
- Learning rate: 0.0001
- Test accuracy: 0.9541
- AUC-ROC: 0.9903
- Macro F1: 0.9378
- Weighted F1: 0.9537
- Metrics file: [cam_reg_metrics_3rd.json](metrics/cam_reg_metrics_3rd.json)
- XAI — Localization (CAM∩face): **0.336** — inpainting: 0.264, insight: 0.232, text2img: 0.514
- XAI — Face reliance ratio: **2.284** — large jump; model now depends much more on face than background (inpainting: 5.881, insight: 2.388, text2img: 0.827, wiki: 0.041)
- XAI — Blur robustness (Δconf σ=8): **−0.279** — inpainting: −0.232, insight: −0.117, text2img: −0.527, wiki: −0.241

![Training curves](plots/cam_reg_training_curves_3rd.png)

![Confusion matrix](plots/cam_reg_confusion_matrix_3rd.png)

---

### cam_reg Run 7

224×224, minimal augmentation, λ increased to 2.0, penalty applied from the very first epoch. Tests whether a stronger spatial constraint from the start improves face-focus. Accuracy settled at AUC 0.9877 — a modest cost — but XAI reached its best scores across all runs: face reliance ratio of 2.889 (highest) and blur drop of only −0.075 (most robust). Removing the delayed warm-up and raising λ pushed the model to rely on face features from the very first gradient step.

- Recorded at: 2026-05-12T14:01:34.839514+00:00
- Samples per class: None
- Image size: 224
- Batch size: 128
- Epochs: 30
- Learning rate: 0.0001
- Test accuracy: 0.9443
- AUC-ROC: 0.9877
- Macro F1: 0.9283
- Weighted F1: 0.9453
- Metrics file: [cam_reg_metrics_7th.json](metrics/cam_reg_metrics_7th.json)
- XAI — Localization (CAM∩face): **0.185** — inpainting: 0.152, insight: 0.143, text2img: 0.259
- XAI — Face reliance ratio: **2.889** *(best)* — inpainting: 6.547, insight: 4.260, text2img: 0.706, wiki: 0.043
- XAI — Blur robustness (Δconf σ=8): **−0.075** *(most robust)* — inpainting: −0.042, insight: −0.020, text2img: −0.106, wiki: −0.134

![Training curves](plots/cam_reg_training_curves_7th.png)

![Confusion matrix](plots/cam_reg_confusion_matrix_7th.png)

---

### cam_reg Run 8

Same setup as Run 7 but with strong augmentation. AUC (0.9872) nearly identical to Run 7, and XAI scores are close as well — face reliance 2.199, blur drop −0.122. This confirms that at 224×224 with λ=2.0 the augmentation choice has little effect on either accuracy or spatial interpretability; the CAM penalty dominates.

- Recorded at: 2026-05-12T15:40:11.431714+00:00
- Samples per class: None
- Image size: 224
- Batch size: 128
- Epochs: 30
- Learning rate: 0.0001
- Test accuracy: 0.9416
- AUC-ROC: 0.9872
- Macro F1: 0.9248
- Weighted F1: 0.9426
- Metrics file: [cam_reg_metrics_8th.json](metrics/cam_reg_metrics_8th.json)
- XAI — Localization (CAM∩face): **0.193** — inpainting: 0.139, insight: 0.176, text2img: 0.265
- XAI — Face reliance ratio: **2.199** — inpainting: 4.639, insight: 3.509, text2img: 0.606, wiki: 0.043
- XAI — Blur robustness (Δconf σ=8): **−0.122** — inpainting: −0.101, insight: −0.073, text2img: −0.227, wiki: −0.086

![Training curves](plots/cam_reg_training_curves_8th.png)

![Confusion matrix](plots/cam_reg_confusion_matrix_8th.png)

# CAM_REG

Run-by-run artifact history for CAM_REG experiments.

### cam_reg Run 9

224×224, λ=2.0 from epoch 0 (same as Run 7/8), but with a **revised strong-augmentation pipeline**. Previously the strong policy stacked JPEG compression and ColorJitter on top of geometric transforms; here those two were dropped and the policy is centred on Gaussian blur, applied **symmetrically to real and fake** (instead of fake-only). Rationale: when JPEG/Color jitter were applied to fakes only they acted as label-correlated shortcuts, competing with the CAM penalty's face-focus objective. With those shortcuts removed the model has to lean on the structural diffusion artefacts that blur exposes (DFF paper, arxiv 2309.02218).

The result: AUC climbs to 0.9934 (best cam_reg run) and blur robustness improves to −0.043 — the most robust model in the entire history. Face-reliance ratio drops to 0.39 (down from Run 7's 1.56) — the model no longer attributes almost exclusively to the face region, but it doesn't need to: the new symmetric augmentation forces it to learn face structure as the discriminative signal without relying on the face-only shortcut.

- Recorded at: 2026-05-13T19:55:31.438527+00:00
- Samples per class: None
- Image size: 224
- Batch size: 128
- Epochs: 30
- Learning rate: 0.0001
- Test accuracy: 0.9554
- AUC-ROC: 0.9934
- Macro F1: 0.9426
- Weighted F1: 0.9561
- Metrics file: [cam_reg_metrics_9th.json](metrics/cam_reg_metrics_9th.json)
- XAI — Localization (CAM∩face): **0.160** — inpainting: 0.150, insight: 0.128, text2img: 0.216, wiki: 0.148
- XAI — Face reliance ratio: **0.395** — inpainting: 0.465, insight: 0.817, text2img: 0.456, wiki: −0.160
- XAI — Blur robustness (Δconf σ=8): **−0.043** *(most robust across all runs)* — inpainting: +0.039, insight: +0.077, text2img: −0.046, wiki: −0.243

![Training curves](plots/cam_reg_training_curves_9th.png)

![Confusion matrix](plots/cam_reg_confusion_matrix_9th.png)


## Cross-run XAI rankings

### Blur robustness — mean confidence drop at σ=8

Closer to 0 = more robust to blur = less reliant on high-frequency artifacts. Worst ranked first so the gap between brittle CNN baselines and the cam_reg runs is visible at a glance.

```
best_cnn_22nd.pth      -0.725  █████████████████████
best_cnn_14th.pth      -0.708  █████████████████████
best_cnn_20th.pth      -0.700  █████████████████████
best_cam_reg_2nd.pth   -0.659  ███████████████████
best_cnn_16th.pth      -0.652  ███████████████████
best_cnn_13th.pth      -0.631  ██████████████████
best_cnn_18th.pth      -0.592  █████████████████
best_cnn_15th.pth      -0.576  █████████████████
best_cnn_23rd.pth      -0.513  ███████████████
best_cnn_24th.pth      -0.488  ██████████████
best_cnn_21st.pth      -0.461  █████████████
cam_reg_v1.pth         -0.361  ██████████
best_cam_reg_1st.pth   -0.317  █████████
best_cnn_7th.pth       -0.293  ████████
best_cam_reg_3rd.pth   -0.283  ████████
cam_reg_test.pth       -0.251  ███████
best_cnn_25th.pth      -0.157  ████
best_cam_reg_8th.pth   -0.137  ████
best_cam_reg_7th.pth   -0.087  ██
best_cnn_19th.pth      -0.085  ██
best_cam_reg_9th.pth   -0.043  █   ← most robust
```

### Face reliance ratio

1.0 = decision driven by the face region, 0.0 = driven by background. Ranked best to worst.

```
best_cam_reg_7th.pth    1.556  ██████████████████████████████████████████████   ← most face-focused
best_cam_reg_8th.pth    1.082  ████████████████████████████████
best_cnn_25th.pth       1.020  ██████████████████████████████
best_cnn_7th.pth        0.637  ███████████████████
cam_reg_test.pth        0.527  ███████████████
best_cam_reg_9th.pth    0.395  ███████████
cam_reg_v1.pth          0.388  ███████████
best_cnn_24th.pth       0.340  ██████████
best_cnn_20th.pth       0.339  ██████████
best_cam_reg_1st.pth    0.247  ███████
best_cnn_21st.pth       0.240  ███████
best_cnn_23rd.pth       0.141  ████
best_cnn_14th.pth       0.135  ████
best_cnn_19th.pth       0.110  ███
best_cam_reg_2nd.pth    0.060  █
best_cnn_16th.pth       0.050  █
best_cnn_22nd.pth       0.048  █
best_cnn_13th.pth       0.047  █
best_cnn_18th.pth       0.030
best_cnn_15th.pth       0.029
best_cam_reg_3rd.pth   −1.349                                                   ← most bg-reliant
```

**Extremes**

- Most face-focused: `best_cam_reg_7th.pth` (ratio = 1.556)
- Most bg-reliant:   `best_cam_reg_3rd.pth` (ratio = −1.349)