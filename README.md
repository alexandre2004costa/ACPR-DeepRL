# Deepfake Faces: Detection, Explanation and Generation

Training networks to spot AI-generated faces, checking whether they really look at the face, and generating new fakes with a GAN and a diffusion model.

<p align="center">
  <img src="docs/media/hero.gif" alt="Sixteen GAN samples turning from noise into faces over 500 training epochs" width="800"><br>
  <sub>The 128 px GAN over 500 epochs. Each tile keeps the same input noise throughout.</sub>
</p>

## About

Group project for **Deep and Reinforcement Learning (M.IA003)** in the Master's in Artificial Intelligence at FEUP/FCUP, University of Porto, built by three students between February and May 2026.

The brief asked for a classifier that separates real from fake faces and a model that generates new fakes. We added a third question: **does the classifier look at the face, or does it rely on shortcuts** such as background and high-frequency artefacts?

The data is [DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace): 30,000 real photos from IMDB-WIKI and 90,000 fakes, split evenly between Stable Diffusion text-to-image, Stable Diffusion inpainting and InsightFace face swaps.

## Results

### Detection

<p align="center">
  <img src="docs/media/diagrams/classifier-results.png" alt="Test AUC: MLP 0.6326, ViT with face penalty 0.9741, CNN with face penalty 0.9934, CNN 0.9995" width="640">
</p>

The CNN reaches 99.0% accuracy when it has seen all three generators. The CNNs were tested on 18,000 images (one quarter real), the MLP and ViT on 9,000 balanced ones, so small gaps between families should not be over-read.

### Unseen generators

<p align="center">
  <img src="docs/media/diagrams/unseen-generators.png" alt="CNN test AUC by generators left out of training. It stays above 0.98 except when inpainting and InsightFace are both left out, where it falls to 0.7868" width="640">
</p>

Leaving out one generator costs little. Trained only on text-to-image fakes, accuracy falls to 55.4% and the model finds just 41% of the fakes. The test set still includes the generators that were seen in training.

### Does it look at the face?

Mostly not. Only 9% of the baseline CNN's Grad-CAM heat falls on the face, and heavy blur removes 0.63 of its confidence on average.

We retrained it with a **face penalty**: the share of heat outside the detected face is added to the loss on fake images.

<p align="center">
  <img src="docs/media/diagrams/blur-robustness.png" alt="Mean confidence lost under heavy blur: 0.63 without the penalty, then 0.32, 0.28, 0.09 and 0.04 for the face-penalty runs" width="640">
</p>

| Model | AUC | Heat on the face | Confidence lost to blur |
|---|---:|---:|---:|
| CNN, no penalty | **0.9995** | 0.09 | 0.63 |
| Penalty 0.5, 128 px | 0.9727 | **0.35** | 0.32 |
| Penalty 2.0, 224 px, blur in training | 0.9934 | 0.16 | **0.04** |

The final model gives up a little AUC for far better blur robustness. Resolution and augmentation also changed between runs, and the last one trained on blurred images, so the gain is not due to the penalty alone.

The ViT got its own version of the penalty. Its heat on the face rose from 0.24 to 0.32, and its AUC from 0.9708 to 0.9741.

### Generation

<p align="center">
  <img src="docs/media/diagrams/generator-fid.png" alt="FID: GAN 25.9 at 32 px, 26.3 at 64 px and 30.2 at 128 px; diffusion 42.2 at 32 px and 45.2 at 64 px" width="640">
</p>

Cropping the training photos to the face was a turning point for both models. The two were scored by separate scripts with different sample counts, so read the gap as indicative.

## Gallery

<table>
  <tr>
    <td width="50%"><img src="docs/media/screenshots/01-cnn-grad-cam.png" alt="Two photos with saliency and Grad-CAM maps; the heat falls on the background and clothing"><br><sub>Baseline CNN: the heat lands beside the face or on clothing</sub></td>
    <td width="50%"><img src="docs/media/screenshots/02-vit-attention.png" alt="Three real photos, all classified correctly, with ViT heatmaps"><br><sub>ViT with the face penalty: correct, but still drawn to backgrounds on real photos</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/screenshots/04-gan-faces-128px.png" alt="Sixteen GAN faces at 128 pixels"><br><sub>GAN samples at 128 px, epoch 500</sub></td>
    <td><img src="docs/media/screenshots/05-diffusion-faces-32px.png" alt="Sixteen diffusion faces at 32 pixels"><br><sub>Diffusion v7 samples at 32 px, epoch 300</sub></td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/media/screenshots/03-gan-progress.png" alt="The same four GAN samples at epochs 2, 10, 20, 50, 200 and 500"><br><sub>The same four GAN samples during training</sub></td>
  </tr>
</table>

▶ [Latent walk (MP4, 10 s)](docs/media/clips/gan-latent-walk.mp4): GAN faces morphing into one another.

## Tech stack and highlights

**Python, PyTorch, torchvision, OpenCV, Hugging Face Diffusers, scikit-learn, Matplotlib, Tkinter**

- **Differentiable face penalty.** The class activation map comes straight from the final layer's weights and features, so it needs no second backward pass ([`cam_regularizer.py`](classifier/xai/cam_regularizer.py)).
- **Three explainability probes.** Grad-CAM overlap with the face, confidence after hiding the face or the background, and confidence under increasing blur.
- **Held-out generator study.** Six runs each leave one or two fake sources out of training.
- **WGAN-GP, tuned over 12 iterations.** Face cropping, critic schedule, instance noise and differentiable augmentation took FID from 88.0 to 26.3 at 64 px.
- **Diffusion from scratch.** A U-Net with time embeddings, self-attention and weight averaging, plus a latent-diffusion experiment that did not beat it.
- **Tracked experiments.** Classifier runs save their plots, and most also save their settings and metrics as JSON.

## Architecture

<p align="center">
  <img src="docs/media/diagrams/pipeline.png" alt="Detection: dataset, classifiers, explainability probes, face penalty, retrain. Generation: cropped real faces, generators, generated faces, evaluation" width="900">
</p>

```
classifier/               MLP, CNN, face-penalty CNN and ViT notebooks
classifier/xai/           Face penalty, probes and two desktop inspection apps
generative/               GAN and diffusion code, GAN sampling app
generative/checkpoints/   Five trained GAN checkpoints
generative/outputs/       Sample grids saved during GAN training
results/                  Logs, metrics, plots and weights by model family
prepare_face_zoom_dataset.py   Crops photos to the detected face
utils.py, result_tracking.py   Data loading and experiment bookkeeping
docs/                     Slides, media and portfolio metadata
```

## Build and run

Requires Python 3.10 or newer. The repository is large (about 4 GB with history), so a shallow clone helps:

```bash
git clone --depth 1 https://github.com/alexandre2004costa/ACPR-DeepRL.git
cd ACPR-DeepRL
python3.12 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The desktop apps and the CNN probes also need Tk. With Homebrew Python, run `brew install python-tk@3.12`.

**Generate faces.** No dataset or GPU needed:

```bash
python generative/generate_ui.py --checkpoint generative/checkpoints/faces_128_500ep.pt
```

**Compare the CNN runs** from their saved metrics:

```bash
python results/cnn/scripts/analyze_metrics.py
python results/cnn/scripts/compare_models.py --xai-dir results/cnn/xai --sort auc desc
```

**Train or run the probes.** Both need the dataset, which is not included. Place it in `data/wiki`, `data/text2img`, `data/inpainting` and `data/insight`. A CUDA GPU is strongly recommended for training.

```bash
# Detect faces once; used by the face penalty and the masking probe
python classifier/xai/precompute_face_masks.py

# Crop the real photos, as used to train the GAN
python prepare_face_zoom_dataset.py --input-dir data/wiki --output-dir data/wiki_facezoom

# Probe the saved CNN checkpoints
python classifier/xai/localization_score.py --csv localization.csv
python classifier/xai/face_mask_test.py --csv face_mask.csv
python classifier/xai/frequency_test.py --csv frequency.csv

# Train
pip install jupyterlab
jupyter lab classifier/CNN_CAM_Reg.ipynb
```

Known gaps:

- The ViT and diffusion weights are not in the repository.
- The ViT tools also need `grad-cam`.
- `generative/diff_eval.py` needs `torchmetrics`, `prdc` and `pot`, and imports `diffusion.py` under its old name, `diff`.

To rebuild the images in this README, run the two scripts in `docs/media/diagrams/src/` (`make_media.py` needs ffmpeg).

## Team

| Member | Main contributions |
|---|---|
| **Alexandre Costa** ([@alexandre2004costa](https://github.com/alexandre2004costa)) | CNN classifier, face penalty, explainability probes, GAN |
| **Afonso Castro** ([@El-Castro](https://github.com/El-Castro)) | Vision Transformer, most of the MLP |
| **Alexandre Ramos** | Diffusion models |

The original team repository is [El-Castro/ACPR-DeepRL](https://github.com/El-Castro/ACPR-DeepRL).

## Links

- [Slides (PDF)](docs/slides.pdf)
- Experiment logs: [CNN](results/cnn/cnn_results_history.md), [ViT](results/vt/vt_results_history.md), [MLP](results/mlp/mlp_results_history.md), [GAN](results/gan/gan_results_history.md), [diffusion](results/diffusion/diff_results_history.md)
- [Assignment brief (PDF)](Project%20Description.pdf)
- Dataset paper: [arXiv:2309.02218](https://arxiv.org/abs/2309.02218)
