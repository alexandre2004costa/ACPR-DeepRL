"""
Interactive GAN face generator — desktop app.

Usage:
  python generate_ui.py
  python generate_ui.py --checkpoint checkpoints/faces_w_metrics4.pt
"""

import argparse
import threading
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.utils as vutils
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox


# ── Generator (same as generate.py) ──────────────────────────────────────────
LATENT_DIM = 100


class Generator(nn.Module):
    def __init__(self, variant: str = "wide"):
        super().__init__()
        if variant == "small":
            layers = [
                nn.ConvTranspose2d(LATENT_DIM, 256, 4, 1, 0, bias=False),
                nn.BatchNorm2d(256), nn.ReLU(True),
                nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128), nn.ReLU(True),
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(True),
                nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False),
                nn.BatchNorm2d(16), nn.ReLU(True),
                nn.ConvTranspose2d(16, 3, 4, 2, 1, bias=False),
                nn.Tanh(),
            ]
        elif variant == "wide":
            layers = [
                nn.ConvTranspose2d(LATENT_DIM, 512, 4, 1, 0, bias=False),
                nn.BatchNorm2d(512), nn.ReLU(True),
                nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
                nn.BatchNorm2d(256), nn.ReLU(True),
                nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128), nn.ReLU(True),
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(True),
                nn.ConvTranspose2d(32, 32, 4, 2, 1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(True),
                nn.Conv2d(32, 32, 3, 1, 1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(True),
                nn.Conv2d(32, 3, 3, 1, 1, bias=False),
                nn.Tanh(),
            ]
        elif variant == "wide_v1":
            layers = [
                nn.ConvTranspose2d(LATENT_DIM, 512, 4, 1, 0, bias=False),
                nn.BatchNorm2d(512), nn.ReLU(True),
                nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
                nn.BatchNorm2d(256), nn.ReLU(True),
                nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128), nn.ReLU(True),
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(True),
                nn.Conv2d(32, 32, 3, 1, 1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(True),
                nn.Conv2d(32, 3, 3, 1, 1, bias=False),
                nn.Tanh(),
            ]
        elif variant == "small_32":
            # 1->4->8->16->32, channels 100->256->128->64->3
            layers = [
                nn.ConvTranspose2d(LATENT_DIM, 256, 4, 1, 0, bias=False),
                nn.BatchNorm2d(256), nn.ReLU(True),
                nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128), nn.ReLU(True),
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
                nn.Tanh(),
            ]
        elif variant == "wide_32":
            # 1->4->8->16->32 with extra refinement convs at 32
            layers = [
                nn.ConvTranspose2d(LATENT_DIM, 512, 4, 1, 0, bias=False),
                nn.BatchNorm2d(512), nn.ReLU(True),
                nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
                nn.BatchNorm2d(256), nn.ReLU(True),
                nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128), nn.ReLU(True),
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.Conv2d(64, 64, 3, 1, 1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.Conv2d(64, 3, 3, 1, 1, bias=False),
                nn.Tanh(),
            ]
        else:
            raise ValueError(f"Unknown variant '{variant}'.")
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


VARIANTS = ("wide", "wide_v1", "small", "wide_32", "small_32")


# ── Model helpers ─────────────────────────────────────────────────────────────
def detect_variant(state_dict: dict) -> str:
    """Pick the variant whose state-dict shape signature matches exactly."""
    target = {k: tuple(v.shape) for k, v in state_dict.items()}
    for variant in VARIANTS:
        candidate = {k: tuple(v.shape) for k, v in Generator(variant).state_dict().items()}
        if candidate == target:
            return variant
    raise ValueError(
        "Checkpoint shape signature does not match any known Generator variant."
    )


def load_generator(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    key = "G_state_dict" if "G_state_dict" in ckpt else "state_dict"
    state_dict = ckpt[key]
    variant = detect_variant(state_dict)
    G = Generator(variant=variant).to(device)
    G.load_state_dict(state_dict)
    G.eval()
    epoch = ckpt.get("epoch", "?")
    return G, variant, epoch


@torch.no_grad()
def generate_images(G, n: int, seed: int | None, device: torch.device) -> Image.Image:
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        noise = torch.randn(n, LATENT_DIM, 1, 1, device=device, generator=gen)
    else:
        noise = torch.randn(n, LATENT_DIM, 1, 1, device=device)
    imgs = (G(noise) + 1) / 2  # [-1,1] → [0,1]
    nrow = max(1, int(n ** 0.5))
    grid = vutils.make_grid(imgs, nrow=nrow, padding=2, normalize=False)
    arr = (grid.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def find_checkpoints(ckpt_dir: Path) -> list[Path]:
    return sorted(ckpt_dir.glob("*.pt")) + sorted(ckpt_dir.glob("*.pth"))


# ── App ───────────────────────────────────────────────────────────────────────
class GanApp(tk.Tk):
    DISPLAY_SIZE = 640

    def __init__(self, initial_checkpoint: Path | None = None):
        super().__init__()
        self.title("GAN Face Generator")
        self.resizable(False, False)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.G = None
        self.last_pil: Image.Image | None = None
        self._generating = False

        script_dir = Path(__file__).resolve().parent
        self.ckpt_dir = script_dir / "checkpoints"
        self.checkpoints = find_checkpoints(self.ckpt_dir)

        self._build_ui()

        # Load the initial checkpoint
        start = initial_checkpoint or (self.checkpoints[-1] if self.checkpoints else None)
        if start:
            self.ckpt_var.set(start.name)
            self._load_checkpoint(start)
        else:
            self._set_status("No checkpoint found. Browse to load one.")

    # ── UI construction ───────────────────────────────────────────────────────
    def _build_ui(self):
        PAD = 8

        # ── Left panel: controls ──────────────────────────────────────────────
        ctrl = ttk.Frame(self, padding=PAD)
        ctrl.grid(row=0, column=0, sticky="ns")

        # Checkpoint selector
        ttk.Label(ctrl, text="Checkpoint").grid(row=0, column=0, columnspan=2, sticky="w")
        self.ckpt_var = tk.StringVar()
        ckpt_names = [p.name for p in self.checkpoints]
        self.ckpt_combo = ttk.Combobox(ctrl, textvariable=self.ckpt_var,
                                       values=ckpt_names, width=22, state="readonly")
        self.ckpt_combo.grid(row=1, column=0, pady=(0, 2))
        self.ckpt_combo.bind("<<ComboboxSelected>>", self._on_ckpt_selected)

        ttk.Button(ctrl, text="Browse…", command=self._browse_ckpt).grid(
            row=1, column=1, padx=(4, 0), pady=(0, 2))

        self.ckpt_info = ttk.Label(ctrl, text="", foreground="gray", font=("", 8))
        self.ckpt_info.grid(row=2, column=0, columnspan=2, sticky="w", pady=(0, PAD))

        ttk.Separator(ctrl, orient="horizontal").grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=4)

        # Number of images
        ttk.Label(ctrl, text="Images (n)").grid(row=4, column=0, columnspan=2, sticky="w")
        self.n_var = tk.IntVar(value=16)
        n_spin = ttk.Spinbox(ctrl, from_=1, to=64, textvariable=self.n_var,
                              width=6, command=self._on_n_changed)
        n_spin.grid(row=5, column=0, sticky="w", pady=(0, PAD))

        # Seed
        ttk.Label(ctrl, text="Seed").grid(row=6, column=0, columnspan=2, sticky="w")
        seed_frame = ttk.Frame(ctrl)
        seed_frame.grid(row=7, column=0, columnspan=2, sticky="w", pady=(0, PAD))
        self.seed_enabled = tk.BooleanVar(value=False)
        ttk.Checkbutton(seed_frame, variable=self.seed_enabled,
                         command=self._on_seed_toggle).pack(side="left")
        self.seed_var = tk.IntVar(value=42)
        self.seed_spin = ttk.Spinbox(seed_frame, from_=0, to=99999,
                                      textvariable=self.seed_var, width=8,
                                      state="disabled")
        self.seed_spin.pack(side="left", padx=(4, 0))

        ttk.Separator(ctrl, orient="horizontal").grid(
            row=8, column=0, columnspan=2, sticky="ew", pady=4)

        # Generate button
        self.gen_btn = ttk.Button(ctrl, text="⟳  Generate", command=self._on_generate)
        self.gen_btn.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(0, 4))

        # Save button
        self.save_btn = ttk.Button(ctrl, text="💾  Save image…", command=self._on_save,
                                    state="disabled")
        self.save_btn.grid(row=10, column=0, columnspan=2, sticky="ew")

        ttk.Separator(ctrl, orient="horizontal").grid(
            row=11, column=0, columnspan=2, sticky="ew", pady=8)

        # Device label
        dev_text = f"Device: {self.device}"
        ttk.Label(ctrl, text=dev_text, foreground="gray", font=("", 8)).grid(
            row=12, column=0, columnspan=2, sticky="w")

        # ── Right panel: image canvas ─────────────────────────────────────────
        S = self.DISPLAY_SIZE
        self.canvas = tk.Canvas(self, width=S, height=S, bg="#1a1a1a",
                                 highlightthickness=0)
        self.canvas.grid(row=0, column=1, padx=(0, 0))
        self.canvas.bind("<Button-1>", lambda _e: self._on_generate())

        self._canvas_img_id = None
        self._photo = None
        self._draw_placeholder()

        # ── Status bar ────────────────────────────────────────────────────────
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(self, textvariable=self.status_var,
                                relief="sunken", anchor="w", padding=(4, 2))
        status_bar.grid(row=1, column=0, columnspan=2, sticky="ew")

        # Bind Enter / Space to generate
        self.bind("<Return>", lambda _e: self._on_generate())
        self.bind("<space>", lambda _e: self._on_generate())

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _set_status(self, msg: str):
        self.status_var.set(msg)
        self.update_idletasks()

    def _draw_placeholder(self):
        S = self.DISPLAY_SIZE
        self.canvas.create_text(S // 2, S // 2, text="Click to generate",
                                 fill="#555", font=("", 16))

    def _show_image(self, pil_img: Image.Image):
        S = self.DISPLAY_SIZE
        display = pil_img.resize((S, S), Image.NEAREST)
        self._photo = ImageTk.PhotoImage(display)
        if self._canvas_img_id is not None:
            self.canvas.itemconfig(self._canvas_img_id, image=self._photo)
        else:
            self._canvas_img_id = self.canvas.create_image(0, 0, anchor="nw",
                                                            image=self._photo)

    # ── Event handlers ────────────────────────────────────────────────────────
    def _on_ckpt_selected(self, _event=None):
        name = self.ckpt_var.get()
        path = self.ckpt_dir / name
        self._load_checkpoint(path)

    def _browse_ckpt(self):
        path = filedialog.askopenfilename(
            title="Select checkpoint",
            filetypes=[("PyTorch checkpoint", "*.pt *.pth"), ("All files", "*.*")],
            initialdir=str(self.ckpt_dir),
        )
        if path:
            p = Path(path)
            if p.name not in [c.name for c in self.checkpoints]:
                self.checkpoints.append(p)
                self.ckpt_combo["values"] = [c.name for c in self.checkpoints]
            self.ckpt_var.set(p.name)
            self._load_checkpoint(p)

    def _load_checkpoint(self, path: Path):
        self._set_status(f"Loading {path.name}…")
        self.gen_btn.config(state="disabled")
        try:
            self.G, variant, epoch = load_generator(path, self.device)
            self.ckpt_info.config(
                text=f"variant={variant}  epoch={epoch}  device={self.device}")
            self._set_status(f"Loaded {path.name}")
            self.gen_btn.config(state="normal")
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))
            self._set_status(f"Failed to load {path.name}")

    def _on_n_changed(self):
        pass  # regenerate automatically on next click

    def _on_seed_toggle(self):
        state = "normal" if self.seed_enabled.get() else "disabled"
        self.seed_spin.config(state=state)

    def _on_generate(self):
        if self.G is None or self._generating:
            return
        self._generating = True
        self.gen_btn.config(state="disabled")
        self._set_status("Generating…")

        n = self.n_var.get()
        seed = self.seed_var.get() if self.seed_enabled.get() else None

        def worker():
            try:
                pil = generate_images(self.G, n, seed, self.device)
                self.after(0, self._on_generated, pil)
            except Exception as exc:
                self.after(0, self._on_generate_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_generated(self, pil: Image.Image):
        self.last_pil = pil
        self._show_image(pil)
        seed_info = f"seed={self.seed_var.get()}" if self.seed_enabled.get() else "random"
        self._set_status(f"Generated {self.n_var.get()} images ({seed_info})  —  click canvas or press Enter/Space to regenerate")
        self.gen_btn.config(state="normal")
        self.save_btn.config(state="normal")
        self._generating = False

    def _on_generate_error(self, msg: str):
        messagebox.showerror("Generation error", msg)
        self._set_status("Generation failed.")
        self.gen_btn.config(state="normal")
        self._generating = False

    def _on_save(self):
        if self.last_pil is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("All files", "*.*")],
            initialfile=f"gan_{self.ckpt_var.get().replace('.pt', '')}.png",
        )
        if path:
            self.last_pil.save(path)
            self._set_status(f"Saved → {path}")


# ── Entry point ───────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Interactive GAN image generator.")
    parser.add_argument("--checkpoint", "-c", type=Path, default=None,
                        help="Checkpoint to load at startup.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = GanApp(initial_checkpoint=args.checkpoint)
    app.mainloop()
