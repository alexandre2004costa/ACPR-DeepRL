# Diffusion Model Evolution

## Version 1 — The AMD Stability Prototype

**Config:**
```
v1: IMAGE_SIZE = 128 | BATCH_SIZE = 32 | TIMESTEPS = 1000 | EPOCHS = 10
v2: IMAGE_SIZE = 128 | BATCH_SIZE = 64 | TIMESTEPS = 1000 | EPOCHS = 200
```

This initial script was designed purely as a "proof of life" to ensure PyTorch could run on an AMD GPU without ROCm drivers crashing. It utilized an extremely lightweight `MicroUNet` and a standard linear noise schedule.

Crucially, all mathematical variance calculations and reverse-diffusion sampling were forced onto the CPU to bypass MIOpen cache bugs.

It had a checkpointing system that tracked the 10-epoch average loss, automatically saving the best model weights (`best_diff.pth`) and generating visual grids to track evolution.

> The simple `MicroUNet` lacked the structural depth needed to reconstruct complex high-frequency details (like facial features).

![v1](v1_epoch10.png)
![v2](v2_epoch200.png)

---

## Version 3 — High Capacity & Time Awareness

**Config:**
```
IMAGE_SIZE = 64 | BATCH_SIZE = 64 | TIMESTEPS = 1000 | EPOCHS = 150
```

A massive architectural overhaul. Replaced the basic model with `HighCapacityUNet`.

- **Time Embeddings:** Added `SinusoidalPositionEmbeddings` so the network knows which step of the denoising process it is on.

- **ResBlocks:** Introduced skip connections, `GroupNorm`, and `SiLU` activations to prevent vanishing gradients.
  
To compensate for the significantly heavier model and prevent the math from exploding, **Gradient Clipping** (`max_norm=1.0`) was added, the learning rate was halved (`5e-5`), and the image resolution was dropped to 64×64.

> The model was finally "smart" enough to learn real structures, but the linear noise schedule was likely destroying too much visual information too early in the diffusion process, making learning inefficient.

![v3_1](v3_epoch110.png)
![v3_2](v3_epoch150.png)
![v3_3](v3-2_epoch170.png)
![v3_4](v3-2_epoch200.png)

---

## Version 4 — The Production Pipeline

**Config:**
```
IMAGE_SIZE = 32 | BATCH_SIZE = 16 (Eff. 64) | TIMESTEPS = 1000 | EPOCHS = 500
```

Introduced state-of-the-art training optimizations to maximize image quality and memory efficiency:

|Feature                   |Effect                                                                                                                                  |
|--------------------------|----------------------------------------------------------------------------------------------------------------------------------------|
|Gradient Accumulation (x4)|Achieved the mathematical stability of a 64 batch size using the VRAM footprint of a 16 batch size.                                     |
|AMP & torch.compile       |Automatic Mixed Precision (16-bit math) dramatically sped up training.                                                                  |
|Self-Attention Block      |Added at the bottleneck to give the model a "global view" of the image, helping coordinate spatial symmetry.                            |
|Cosine Schedule           |Replaced the linear schedule. Adds noise more gently, preserving mid-level image details much longer during training.                   |
|EMA Shadow Model          |Maintained an Exponential Moving Average of the weights for sampling, resulting in significantly cleaner, less erratic image generation.|


> Resolution was dropped to 32×32 to allow for 500 epochs of training with the heavy Self-Attention blocks. The model was learning fast, but evaluating the outputs revealed a new bottleneck: the model was spending too much capacity trying to learn the complex backgrounds of the Wikipedia dataset rather than the human faces.

![v4-2](v4-2_epoch50.png)
![v4_1](v4_epoch150.png)
![v4_2](v4_epoch200.png)
![v4_3](v4_epoch350.png)

---

## Version 5 — The Colab Migration

**Config:**
```
IMAGE_SIZE = 32 | BATCH_SIZE = 16 (Eff. 64) | TIMESTEPS = 1000 | EPOCHS = 250
```

Migrated the training environment from local AMD hardware to Google Colab (NVIDIA). Stripped out all AMD spoofing and CPU-offloading guardrails.

- **cuDNN & TF32:** Enabled `cudnn.benchmark` and TensorFloat-32 for massive speed multipliers on Ampere architecture GPUs.

- **100% GPU Execution:** The variance schedules, noise injection (`q_sample`), and reverse diffusion sampling loop were all moved natively to the GPU.

- **Dataloader Tweaks:** Adjusted persistent workers to prevent Colab CPU bottlenecking.

> This setup focused on accepting a newly cleaned dataset (using a face cropper model), which should finally allow the Attention blocks to focus 100% of their parameters on generating coherent facial structures.

### Evaluation Metrics

Name                                 | Score
------------------------------------ | ---------------
Generated vs Real Samples Evaluated: | 3500
Fréchet Inception Distance (FID):    | 212.5914
Kernel Inception Distance (KID):     | 0.2520 ± 0.0239
Inception Score (IS):                | 4.3648 ± 0.1600
Maximum Mean Discrepancy (MMD):      | 0.000571
Sliced Wasserstein Distance:         | 0.1563
Precision (Quality/Fidelity):        | 0.6460
Recall (Diversity/Coverage):         | 0.3231
LPIPS Diversity Score:               | 0.5858

![v5_1](v5_epoch240.png)
![v5_2](v5_epoch250.png)

---

## Version 6 — Calibrated Compass

**Config:**
```
IMAGE_SIZE = 64 | BATCH_SIZE = 64 | TIMESTEPS = 1000 | EPOCHS = 200
```

- **New UNet:** Upgraded to a higher-capacity architecture. Added a third downsampling stage to push the bottleneck to 8x8, giving the model the global receptive field required to understand full facial structures. Integrated Attention blocks at the 16x16 level to capture complex spatial relationships.

- **Back to linear schedule:** Switched from an unstable cosine schedule to a standard linear beta schedule. This prevented the mathematical singularities and exploding pixel values (neon static) caused by extreme alpha drops at the final timesteps.

- **Removed clamping on sample:** Stripped out the arbitrary clamping bounds during the intermediate steps of the reverse diffusion loop. Allowing the noisy states to drift naturally prevented the mathematical variance collapse (dark red/black static) that was suffocating the generated images.

- **Adjusted Learning Rate:** Bumped the learning rate to 1e-4 for better convergence.

> This setup focused on stabilizing the underlying mathematical framework and giving the U-Net enough depth to transition from simply removing localized static to actually learning and generating global facial structures.

### Evaluation Metrics

Name                                 | Score
------------------------------------ | ---------------
Generated vs Real Samples Evaluated: | 3500
Fréchet Inception Distance (FID):    | 45.1770
Kernel Inception Distance (KID):     | 0.0249 ± 0.0074
Inception Score (IS):                | 2.6570 ± 0.1285
Maximum Mean Discrepancy (MMD):      | 0.000572
Sliced Wasserstein Distance:         | 0.0843
Precision (Quality/Fidelity):        | 0.8457
Recall (Diversity/Coverage):         | 0.3711
LPIPS Diversity Score:               | 0.5362

![v6_1](v6_epoch200.png)
![v6_2](v6_epoch250.png)

---

## Version 7 — Cosine LR

**Config:**
```
IMAGE_SIZE = 32 | BATCH_SIZE = 64 | TIMESTEPS = 1000 | EPOCHS = 300 | SAMPLE_SIZE = 5000
```

- **Smaller image:** Since it's being run locally, the image size had to be scaled back to 32x32. This drastically reduced the VRAM footprint, allowing for much faster iteration times on a personal PC.

- **Cosine learning rate:** Switched from a static learning rate to a CosineAnnealingLR scheduler (decaying from 1e-4 down to 1e-6). This solved the "melting" phase by acting like a painter's brush—starting with a thick brush to quickly learn macro facial layouts, and smoothly transitioning to a fine-tip brush to lock in crisp, delicate details without overshooting the math.

- **Widened the U-Net:** Because we lost spatial resolution (dropping from 64x64), we compensated by increasing the network's parameter capacity. We bumped the base channel count (c) from 64 to 128, giving the model significantly more parameters per pixel to decipher structures in a highly compressed space.

- **Realigned Attention Blocks:** Adjusted the "Resolution Geography" of the U-Net. Because the starting image shrank, the attention blocks were moved to ensure they specifically target the 16x16 and 8x8 feature maps—the "Goldilocks Zone" for learning long-range spatial relationships like facial symmetry.


> This setup focused on migrating to a local testing environment, trading raw pixel count for a wider, smarter architecture, and introducing learning rate decay to finally cure the "melted" facial features.

### Evaluation Metrics

Name                                 | Score
------------------------------------ | ---------------
Generated vs Real Samples Evaluated: | 3500
Fréchet Inception Distance (FID):    | 42.2079
Kernel Inception Distance (KID):     | 0.0226 ± 0.0056
Inception Score (IS):                | 2.8306 ± 0.1004
Maximum Mean Discrepancy (MMD):      | 0.000575
Sliced Wasserstein Distance:         | 0.1224
Precision (Quality/Fidelity):        | 0.9574
Recall (Diversity/Coverage):         | 0.2746
LPIPS Diversity Score:               | 0.4728

![v7_1](v7_epoch200.png)
![v7_2](v7_epoch300.png)

---

## Version 7.5 — LDM

**Config:**
```
IMAGE_SIZE = 128 | BATCH_SIZE = 64 | TIMESTEPS = 1000 | EPOCHS = 200 | SAMPLE_SIZE = 5000
```

- **VAE Model:** Integrated the `tabilityai/sd-vae-ft-ema` pre-trained autoencoder (the engine behind Stable Diffusion 1.5). This model was chosen for its EMA-fine-tuned decoder, which preserves sharp edges and vibrant colors. It acts as a heavy-duty compressor, mathematically squashing the 128x128x3 RGB images down into a highly efficient 16x16x4 latent grid.

- **LDM Approach:** Transitioned the architecture from pure Pixel-Space to a Latent Diffusion Model (LDM). The U-Net was trained exclusively on adding and removing noise from these tiny 16x16 latents, and the VAE was only engaged at the very end of the generation loop to decode the predicted latents back into 128x128 high-resolution faces.

- **DDIM Sampling:** Transitioned the generation loop from standard DDPM to Denoising Diffusion Implicit Models (DDIM). This drastically accelerates the evaluation phase, allowing the model to generate the exact same high-quality faces in just 50 steps without requiring any retraining of the underlying U-Net.

> This setup was an experimental alternative focused on leveraging pre-trained compression networks to push the generation resolution to 128x128, effectively doubling the image quality without suffering the massive VRAM and training time penalties of pure pixel-space diffusion.

### Evaluation Metrics

Name                                 | Score
------------------------------------ | ---------------
Generated vs Real Samples Evaluated: | 3500
Fréchet Inception Distance (FID):    | 248.8560
Kernel Inception Distance (KID):     | 0.2488 ± 0.0241
Inception Score (IS):                | 4.4285 ± 0.1794
Maximum Mean Discrepancy (MMD):      | 0.000572
Sliced Wasserstein Distance:         | 0.1986
Precision (Quality/Fidelity):        | 0.2711
Recall (Diversity/Coverage):         | 0.0297
LPIPS Diversity Score:               | 0.6717

![v7-5_1](v7-5_ldm_epoch60.png)
![v7-5_2](v7-5_ldm_epoch110.png)
![v7-5_3](v7-5_ldm_epoch190.png)

Comparison between DDPM and DDIM image generation. Based on the Version 7 model.

![ddpim_vs_ddpm](ddim_ddpm.png)
---