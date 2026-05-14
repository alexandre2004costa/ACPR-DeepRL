# ACPR-DeepRL

Deepfake / AI-generated-face detection — a side-by-side study of classifiers (MLP, CNN, Vision Transformer, CAM-regularised CNN) trained to tell real faces from images produced by three generative pipelines (Stable Diffusion text-to-image, Stable Diffusion inpainting, InsightFace face swap). The project also includes the generative side (a WGAN-GP face generator and a DDPM/diffusion notebook) used both as data sources and as comparison baselines.

The central research question: do these classifiers actually *look at the face* when deciding, or do they latch onto incidental high-frequency / compression artefacts? To answer that, every classifier is paired with three XAI probes (Grad-CAM ∩ face overlap, face-vs-background reliance, Gaussian-blur robustness), and the CAM-regularised CNN adds a spatial penalty that explicitly pushes attribution onto the face region during training.

## Repository layout

```
ACPR-DeepRL/
├── data/                                   # Image corpora (gitignored, ~tens of GB)
│   ├── wiki/                                  Real faces (IMDB-Wiki). Subfolders 00–99.
│   ├── wiki_facezoom/                         Real faces, cropped to face box (for CAM-Reg training).
│   ├── text2img/                              Stable Diffusion 1.5 text-to-image fakes.
│   ├── inpainting/                            SD-1.5 inpainted fakes.
│   └── insight/                               InsightFace face-swap fakes.
│
├── classifier/                             # All discriminative models
│   ├── MLP.ipynb                              Flat-pixel MLP baseline.
│   ├── CNN.ipynb                              RegNet_Y_800MF transfer-learning CNN.
│   ├── CNN_CAM_Reg.ipynb                      Same backbone + Grad-CAM spatial penalty (face-focused).
│   ├── VT.ipynb                               Vision Transformer baseline.
│   └── xai/
│       ├── cam_regularizer.py                 Differentiable CAM-into-face ellipse loss (training-time).
│       ├── face_localization.py               YuNet wrapper used by the probes.
│       ├── precompute_face_masks.py           One-shot: caches per-image face masks → speeds probes up.
│       ├── localization_score.py              Probe: Grad-CAM ∩ face overlap → results/cnn/xai/localization.csv
│       ├── face_mask_test.py                  Probe: drop-confidence when face / bg is zeroed → face_mask.csv
│       ├── frequency_test.py                  Probe: drop-confidence under Gaussian blur (σ=1..8) → frequency.csv
│       ├── cnn_ui.py / vt_ui.py               Gradio-style UIs to inspect a single image.
│       └── vt_localization_score.py           Localization probe wired to ViT attention.
│
├── generative/                             # Generative models (data sources + study)
│   ├── gan.ipynb                              WGAN-GP face generator (128×128).
│   ├── diffusion.ipynb                        DDPM face generator.
│   ├── generate_ui.py                         CLI/UI to sample from a checkpoint.
│   ├── checkpoints/                           Saved generator weights (.pt).
│   └── outputs/                               Generated samples per run.
│
├── results/                                # Every recorded experiment (kept in git)
│   ├── cnn/
│   │   ├── metrics/                           One *_metrics_*.json per run (config + scores).
│   │   ├── models/                            best_<prefix>_<Nth>.pth checkpoints.
│   │   ├── plots/                             Training curves, confusion matrices, explanations.
│   │   ├── xai/                               XAI CSV outputs (localization, face_mask, frequency).
│   │   ├── scripts/
│   │   │   ├── analyze_metrics.py               Group runs by held-out source, print summary tables.
│   │   │   ├── compare_models.py                Unified table (metrics + XAI), filter/sort/export.
│   │   │   └── cleanup_duplicates.py            Detect duplicate configs, keep the highest-AUC run.
│   │   ├── cnn_results_history.md             Human-readable narrative of every run.
│   │   └── comparison.md                      Latest auto-generated comparison table.
│   ├── mlp/, vt/, gan/                       Same shape per model family.
│
├── models/                                 # External pre-trained weights (not training output)
│   └── face_detection_yunet_2023mar.onnx     YuNet face detector (auto-downloaded if missing).
│
├── prepare_face_zoom_dataset.py            # Crop every image in a folder to its strongest face box.
├── result_tracking.py                      # Shared bookkeeping: prepare_results_run / save_run_summary.
├── utils.py                                # Dataset assembly: build_sample(), source dirs, training loop helpers.
├── global.env  /  test.env                 # Hyper-param presets (sample count, image size, lr, etc.).
├── requirements.txt
└── Project Description.pdf                 # Original assignment brief.
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

GPU is strongly recommended — the CNN/ViT notebooks expect CUDA. The XAI probes and `prepare_face_zoom_dataset.py` will run on CPU but slowly.

## Data preparation

The `data/` folder is gitignored. You need:

1. **Real faces** in `data/wiki/` (IMDB-Wiki dataset, organised in 100 subfolders `00/`–`99/`).
2. **Fake faces** in `data/text2img/`, `data/inpainting/`, `data/insight/` — each with the same subfolder layout. These are the three generators the classifiers learn to distinguish.

Once the raw folders are in place, two preprocessing steps depend on which model you'll train next:

### A. Standard CNN / MLP / ViT — no preprocessing needed
`utils.py:build_sample()` walks the four folders, samples up to `CLA_SAMPLES_PER_CLASS` images per class, and produces stratified train/val/test splits. The notebooks call it directly.

### B. CAM-regularised CNN — face-zoom the real-face folder

`CNN_CAM_Reg.ipynb` assumes the face fills (most of) the frame so the fixed centre-ellipse CAM mask is valid. Run the face-zoom script once on the real folder (and any fake folder where faces aren't already centred):

```bash
python prepare_face_zoom_dataset.py \
  --input-dir  data/wiki \
  --output-dir data/wiki_facezoom
```

On first run the script downloads the YuNet detector to `models/face_detection_yunet_2023mar.onnx`. Images without a detectable face are dropped. The notebook then points its real-folder constant at `data/wiki_facezoom/`.

### C. XAI probes — precompute face masks (optional but much faster)

```bash
python classifier/xai/precompute_face_masks.py
```

This caches one mask per image so `face_mask_test.py` and `localization_score.py` don't redetect on every run.

## Running the models

Every classifier notebook uses the same convention: a `RUN_NOTES` cell at the top encodes the config, then `prepare_results_run(...)` from [result_tracking.py](result_tracking.py) auto-assigns an ordinal label (`1st`, `2nd`, …) and writes everything under `results/<family>/`:

- model checkpoint → `results/<family>/models/best_<prefix>_<Nth>.pth`
- training curves + confusion matrix → `results/<family>/plots/`
- config + final metrics → `results/<family>/metrics/<prefix>_metrics_<Nth>.json`
- a new entry appended to `results/<family>/<prefix>_results_history.md`

### MLP baseline
```bash
jupyter lab classifier/MLP.ipynb
```
Run-all. Outputs to `results/mlp/`.

### CNN (transfer-learned RegNet_Y_800MF)
```bash
jupyter lab classifier/CNN.ipynb
```
Top of the notebook lets you toggle `STRONG_AUGMENTATION`, the held-out source(s), dropout, and backbone LR factor. Outputs to `results/cnn/`.

### CNN with CAM-regularisation
```bash
jupyter lab classifier/CNN_CAM_Reg.ipynb
```
Needs the `_facezoom` folders (see step B). Adds `λ × L_cam` to the BCE loss; tune `LAMBDA_MAX`, `LAMBDA_START`, `LAMBDA_END` at the top. Outputs to `results/cnn/` under the `cam_reg_` prefix, sharing the same model/plot/metrics folders as the plain CNN.

### Vision Transformer
```bash
jupyter lab classifier/VT.ipynb
```
Outputs to `results/vt/`.

### Generative models
```bash
jupyter lab generative/gan.ipynb         # WGAN-GP
jupyter lab generative/diffusion.ipynb   # DDPM
python generative/generate_ui.py         # sample from a saved checkpoint
```

## Inspecting and comparing results

After at least one classifier run exists:

```bash
# Grouped tables by held-out source (CNN only)
python results/cnn/scripts/analyze_metrics.py

# Unified table: metrics + XAI scores, sortable / filterable / exportable
python results/cnn/scripts/compare_models.py --xai-dir results/cnn/xai --sort auc desc
python results/cnn/scripts/compare_models.py --filter held_out=insight
python results/cnn/scripts/compare_models.py --markdown results/cnn/comparison.md

# Find duplicate-config runs and (optionally) delete the worse ones
python results/cnn/scripts/cleanup_duplicates.py            # dry-run
python results/cnn/scripts/cleanup_duplicates.py --execute  # actually delete
```

Two override hooks at the top of [compare_models.py](results/cnn/scripts/compare_models.py):

- `MANUAL_NAMES` — re-label specific runs in the table without touching the JSON.
- `EXCLUDE_RUNS` — hide specific runs from the table / CSV / Markdown entirely.

## Running the XAI probes on a saved checkpoint

```bash
python classifier/xai/localization_score.py    # CAM ∩ face overlap → localization.csv
python classifier/xai/face_mask_test.py        # face-off / bg-off Δconf → face_mask.csv
python classifier/xai/frequency_test.py        # Δconf at σ=1..8 → frequency.csv
```

All three drop their CSVs into `results/cnn/xai/`, keyed by checkpoint name so `compare_models.py --xai-dir results/cnn/xai` can join them onto the metrics rows.

## Where to look first

- **Narrative of every CNN/cam_reg run** with rationale, metrics, XAI numbers, and training-curve images: [results/cnn/cnn_results_history.md](results/cnn/cnn_results_history.md).
- **Per-model histories**: `results/<family>/<prefix>_results_history.md`.
