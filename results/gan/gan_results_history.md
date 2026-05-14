# GAN

## First try
**Hash:** `81cb453`

**Config:**
```
IMAGE_SIZE = 128 | BATCH_SIZE = 32 | LATENT_DIM = 100 | EPOCHS = 30
```

Basic GAN architecture with saturating loss. The generator was penalized with `log(1 - D(G(z)))`, which causes near-zero gradients early in training when D is too strong, making it very hard for G to learn.

![output](gan_first.png)

---

## Second try
**Hash:** `022e928`

**Config:** same as above, 5 epochs — no visual results.

Switched to a **non-saturating loss** for the generator:

```python
# Before (saturating — vanishing gradients early in training)
loss_G = criterion(D(G(noise)), torch.ones(b,1,1,1).to(DEVICE))

# After (non-saturating — stronger gradients when D is confident)
loss_G = -torch.mean(torch.log(D(G(noise)) + 1e-8))
```

This provides a much stronger gradient signal to G when D is winning, preventing early training collapse.

---

## Third try
**Hash (WGAN added):** `945e2dd` | **Hash (results):** `edf3db5`

**Config:** same, 50 epochs

Introduced **Wasserstein GAN with Gradient Penalty (WGAN-GP)**, which replaces the binary cross-entropy loss with the Wasserstein distance — theoretically a more stable and meaningful training signal. However, training was very unstable with extreme loss values.

![output](gan_GP.png)

> The instability likely came from the architecture not being adapted for WGAN-GP yet (no proper critic, no N_CRITIC scheduling).

---

## Fourth try
**Hash:** `5308913`

Rewrote the approach as a proper Python script (`generative.py`) instead of a notebook. Also experimented with **progressive growing** (dynamic resolution increases) in `generative2.ipynb`.

![output](gan_output_1st.png)

> Moving to a script enabled proper training loops and checkpointing. The progressive growing experiment aimed to help the model learn coarse structure first before fine details.

---

## Fifth try
**Hash:** `87037d0`

**Config:**
```
IMAGE_SIZE = 128 | BATCH_SIZE = 128 | LATENT_DIM = 100 | EPOCHS = 100
```

Added several stability techniques:
- **Lower D learning rate** — D learns slower, giving G more room to improve before being overwhelmed
- **N_CRITIC = 2** — G trains twice per D step, helping G keep up
- **Instance noise** — Gaussian noise added to both real and fake images before D sees them, preventing D from exploiting low-level statistics to distinguish real from fake
- **Metrics tracking** — added evaluation (no results saved)

![output](gan_output_2nd.png)

> Despite the improvements, 128×128 resolution with a small batch of 32 was making training very slow and unstable. D was still winning too easily.

---

## Sixth try
**Hash:** `db48612`

**Config:**
```
IMAGE_SIZE = 64 | BATCH_SIZE = 128 | LATENT_DIM = 100 | EPOCHS = 100 | N_CRITIC = 5
```

Dropped resolution to **64×64** for faster iteration. Increased N_CRITIC to **5** (the standard for WGAN-GP), giving D 5 updates per G update so it stays a reliable critic.

![output](gan_6.png)

> Faster training allowed more experimentation, but results were still poor. D at N_CRITIC=5 was likely too strong, suppressing the gradient signal to G.

---

## Seventh try — Best GP-WGAN run
**Hash:** `050c32d`

**Config:**
```
samples=all | epochs=200 | batch=64 | n_critic=3 | lr_g=1e-4 | lr_d=1e-4
noise_std=0.02 | sn=False | eval_samples=30000
```

Key changes from the sixth try that drove the improvement:

| Parameter | 6th try | 7th try | Effect |
|---|---|---|---|
| Batch size | 128 | **64** | More gradient updates per epoch, smoother convergence |
| Epochs | 100 | **200** | More training time for G to stabilize |
| N_CRITIC | 5 | **3** | G trains more frequently relative to D |
| Instance noise | off | **0.02 std** | Prevents D from exploiting pixel-level artifacts |
| Training data | train split | **all 30k real** | More real samples for D to learn from |

The full env-var config system was also introduced, making runs reproducible and scriptable.

![output](gan_output_3nd.png)

**Evaluation metrics:**
```
FID                  88.0103  ↓ lower is better
MMD                   0.0020  ↓ lower is better
Sliced Wasserstein    0.1043  ↓ lower is better
Inception Score       4.6610  ↑ higher is better
Precision             0.3910  ↑ higher is better
Recall                0.1792  ↑ higher is better
```

---

## Eighth try — 500 epochs
**Hash:** `5980cf9`

Same setup as the seventh try, extended to **500 epochs** with increased generator network capacity. No meaningful improvement over 200 epochs — the model had plateaued.

![output](gan_output_4th.png)

> The FID and IS scores did not improve, suggesting the bottleneck was no longer training time or model capacity, but the quality/nature of the input data itself.

---

## Ninth try — Face-cropped input
**Hash:** `50dea05`

Changed the input preprocessing pipeline: instead of using raw images, **YuNet face detection** was used to crop and align only the face region before feeding into the GAN.

```python
DEFAULT_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
```

50-epoch run to validate the new data pipeline.

![output](gan_output_6th.png)

> The hypothesis was that the previous plateau was caused by the GAN wasting capacity on background variation. Cropping to faces only gives the model a more uniform, focused distribution to learn.


## Tenth try 

200 epoch train
N_Critic drop to 1
![output](epoch_200.png)

    Metric                              Value  Direction
    -------------------------------------------------------
    FID                               26.2939  ↓ lower is better
    MMD                                0.0020  ↓ lower is better
    Sliced Wasserstein                 0.0376  ↓ lower is better
    Inception Score                    3.0269  ↑ higher is better
    Precision                          0.7497  ↑ higher is better
    Recall                             0.5607  ↑ higher is better

## Eleventh try 

200 epoch train
Added diff augmentation, DIFFAUG_POLICY = "color,translation,cutout" 
![output](epoch_200_diff.png)

    Metric                              Value  Direction
    -------------------------------------------------------
    FID                               38.5264  ↓ lower is better
    MMD                                0.0020  ↓ lower is better
    Sliced Wasserstein                 0.0541  ↓ lower is better
    Inception Score                    2.8507  ↑ higher is better
    Precision                          0.6997  ↑ higher is better
    Recall                             0.3393  ↑ higher is better

## Twelfth try 

500 epoch train
Added diff augmentation, DIFFAUG_POLICY = "color,translation,cutout".
Increased image size to 128
![output](epoch_500.png)

    Metric                              Value  Direction
    -------------------------------------------------------
    FID                               30.1700  ↓ lower is better
    MMD                                0.0020  ↓ lower is better
    Sliced Wasserstein                 0.0468  ↓ lower is better
    Inception Score                    3.2510  ↑ higher is better
    Precision                          0.7170  ↑ higher is better
    Recall                             0.5180  ↑ higher is better