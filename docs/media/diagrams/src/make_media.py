"""Rebuild the hero GIF, clips, thumbnail and gallery images in docs/media.

Uses the saved training grids, plots and 128 px GAN checkpoint. Needs torch,
torchvision, Pillow, matplotlib and ffmpeg.
Run from the repository root: python docs/media/diagrams/src/make_media.py
"""
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

MEDIA = Path(__file__).resolve().parents[2]
ROOT = MEDIA.parents[1]
GRIDS = ROOT / "generative/outputs/faces_128_500ep"
DARK, WHITE, MUTED, BLUE = "#14171c", "#ffffff", "#a5adba", "#4d9bf0"


def font(size, bold=False):
    weight = "bold" if bold else "normal"
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight)), size)


def tiles(epoch):
    grid = Image.open(GRIDS / f"epoch_{epoch:03d}.png").convert("RGB")
    return [grid.crop((2 + c * 130, 2 + r * 130, 130 + c * 130, 130 + r * 130)) for r in range(4) for c in range(4)]


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


def encode(folder, fps, out):
    ffmpeg("-framerate", fps, "-i", folder / "%04d.png", "-c:v", "libx264", "-crf", 20, "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", out)


def training_frame(epoch):
    """The 16 fixed-noise samples in two rows, with an epoch counter."""
    im = Image.new("RGB", (800, 256), DARK)
    for i, tile in enumerate(tiles(epoch)):
        im.paste(tile.resize((98, 98), Image.LANCZOS), (1 + i % 8 * 100, 1 + i // 8 * 100))
    d = ImageDraw.Draw(im)
    d.text((12, 228), "GAN learning to draw faces", font=font(16, True), fill=WHITE, anchor="lm")
    d.text((788, 228), f"epoch {epoch}", font=font(16), fill=MUTED, anchor="rm")
    d.rectangle((0, 251, 800, 255), fill="#2b3038")
    d.rectangle((0, 251, 800 * epoch / 500, 255), fill=BLUE)
    return im


def training():
    # Early epochs change fastest, so they get more frames.
    epochs = [*range(2, 41, 2), *range(44, 101, 4), *range(120, 501, 20)]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i, epoch in enumerate(epochs + [500] * 16):
            training_frame(epoch).save(tmp / f"{i:04d}.png")
        ffmpeg("-framerate", 8, "-i", tmp / "%04d.png", "-filter_complex",
               "split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
               MEDIA / "hero.gif")


def generator():
    """The 'wide' 128 px generator from generative/gan.ipynb."""
    layers, channels = [], [100, 512, 256, 128, 64, 32, 32]
    for i, (a, b) in enumerate(zip(channels, channels[1:])):
        layers += [nn.ConvTranspose2d(a, b, 4, 1 if i == 0 else 2, 0 if i == 0 else 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True)]
    layers += [nn.Conv2d(32, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True), nn.Conv2d(32, 3, 3, 1, 1, bias=False), nn.Tanh()]
    model = nn.Module()
    model.net = nn.Sequential(*layers)
    state = torch.load(ROOT / "generative/checkpoints/faces_128_500ep.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["G_state_dict"])
    return model.net.eval()


@torch.no_grad()
def latent_walk(keys=6, steps=40):
    """Eight faces morphing along a closed loop of random latent vectors."""
    net = generator()
    # Scaled below 1 to stay near typical faces; full-strength noise fails more often.
    z = 0.75 * torch.randn(keys, 8, 100, generator=torch.Generator().manual_seed(3))
    with tempfile.TemporaryDirectory() as tmp:
        for n in range(keys * steps):
            k, t = n // steps, n % steps / steps
            t = t * t * (3 - 2 * t)
            a, b = z[k], z[(k + 1) % keys]
            mix = ((1 - t) * a + t * b) / ((1 - t) ** 2 + t ** 2) ** 0.5  # keeps the variance constant
            faces = ((net(mix[:, :, None, None]) + 1) * 127.5).byte().permute(0, 2, 3, 1).numpy()
            im = Image.new("RGB", (1032, 520), DARK)
            for i, face in enumerate(faces):
                im.paste(Image.fromarray(face).resize((256, 256), Image.BICUBIC), (1 + i % 4 * 258, 2 + i // 4 * 260))
            im.save(Path(tmp) / f"{n:04d}.png")
        encode(Path(tmp), 24, MEDIA / "clips/gan-latent-walk.mp4")


def stills():
    shots = MEDIA / "screenshots"
    cam = Image.open(ROOT / "results/cnn/plots/cnn_explanations_13th.png").convert("RGB")
    out = Image.new("RGB", (1800, 1222), "white")           # header, then rows 2 and 4
    out.paste(cam.crop((0, 0, 1800, 50)), (0, 0))
    out.paste(cam.crop((0, 636, 1800, 1222)), (0, 50))
    out.paste(cam.crop((0, 1808, 1800, 2394)), (0, 636))
    out.resize((1200, 815), Image.LANCZOS).save(shots / "01-cnn-grad-cam.png", optimize=True)

    vit = Image.open(ROOT / "results/vt/plots/vt_attention_maps_5th.png").convert("RGB")
    vit.crop((0, 0, 1800, 1200)).resize((1200, 800), Image.LANCZOS).save(shots / "02-vit-attention.png", optimize=True)

    strip = Image.new("RGB", (6 * 264, 296), "white")
    d = ImageDraw.Draw(strip)
    for i, epoch in enumerate((2, 10, 20, 50, 200, 500)):
        for j, n in enumerate((0, 2, 9, 11)):
            strip.paste(tiles(epoch)[n], (i * 264 + j % 2 * 130, j // 2 * 130))
        d.text((i * 264 + 129, 278), f"Epoch {epoch}", font=font(18), fill="#191919", anchor="mm")
    strip.save(shots / "03-gan-progress.png", optimize=True)

    Image.open(GRIDS / "epoch_500.png").convert("RGB").save(shots / "04-gan-faces-128px.png", optimize=True)
    diffusion = Image.open(ROOT / "results/diffusion/v7_epoch300.png").convert("RGB")
    diffusion.crop((10, 32, 630, 190)).save(shots / "05-diffusion-faces-32px.png", optimize=True)


def thumbnail():
    im = Image.new("RGB", (1280, 720), DARK)
    for i, tile in enumerate(tiles(500)):
        im.paste(tile.resize((178, 178), Image.LANCZOS), (560 + i % 4 * 180, 1 + i // 4 * 180))
    d = ImageDraw.Draw(im)
    d.text((56, 250), "Deepfake\nFaces", font=font(68, True), fill=WHITE, spacing=10)
    d.text((58, 440), "Detecting them, explaining\nthe detector, making new ones", font=font(25), fill=MUTED, spacing=10)
    d.rectangle((58, 216, 138, 223), fill=BLUE)
    im.save(MEDIA / "thumbnail.png", optimize=True)


if __name__ == "__main__":
    stills()
    thumbnail()
    training()
    latent_walk()
