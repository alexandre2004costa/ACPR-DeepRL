"""
CNN Deepfake Detector — interactive XAI app.
Shows saliency maps and Grad-CAM for models stored in results/cnn/models/

Usage:
  python cnn_ui.py
  python cnn_ui.py --checkpoint ../results/cnn/models/best_cnn_24th.pth
"""

import argparse
import random
import threading
from pathlib import Path

import numpy as np
from face_localization import build_yunet, grad_cam_face_score, DEFAULT_MODEL_PATH
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import regnet_y_800mf
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib.cm as cm


# ── Constants ─────────────────────────────────────────────────────────────────
IMAGE_SIZE = 128
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
CLASSES = ["Real", "Fake"]

INFER_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

_MEAN_T = torch.tensor(MEAN).view(3, 1, 1)
_STD_T  = torch.tensor(STD).view(3, 1, 1)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    img = (t.cpu() * _STD_T + _MEAN_T).clamp(0, 1)
    return Image.fromarray((img.permute(1, 2, 0).numpy() * 255).astype(np.uint8))


# ── Project paths ─────────────────────────────────────────────────────────────
def _find_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "utils.py").exists():
            return candidate
    return start.parent

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = _find_root(SCRIPT_DIR)
DATA_DIR     = PROJECT_ROOT / "data"
CNN_DIR      = PROJECT_ROOT / "results" / "cnn" / "models"


def infer_label(folder_name: str) -> int | None:
    """Guess Real/Fake from the folder name; returns None if ambiguous."""
    name = folder_name.lower()
    if any(k in name for k in ("wiki", "real")):
        return 0
    if any(k in name for k in ("fake", "text", "inpaint", "insight", "sd", "gen", "ai", "diffus")):
        return 1
    return None


def discover_sources(data_dir: Path) -> dict[str, tuple[Path, int | None]]:
    """Scan data/ and return {folder_name: (path, auto_label)} for every
    subfolder that contains at least one image file."""
    sources: dict[str, tuple[Path, int | None]] = {}
    if not data_dir.exists():
        return sources
    for folder in sorted(data_dir.iterdir()):
        if not folder.is_dir():
            continue
        # Fast existence check — stop after finding one image
        has_img = next(
            (f for f in folder.rglob("*") if f.suffix.lower() in IMG_EXTS), None
        ) is not None
        if has_img:
            sources[folder.name] = (folder, infer_label(folder.name))
    return sources


# ── Model ─────────────────────────────────────────────────────────────────────
def load_model(path: Path, device: torch.device) -> nn.Module:
    state = torch.load(path, map_location=device, weights_only=False)
    if "fc.1.weight" in state:
        out_features, in_features = state["fc.1.weight"].shape
        model = regnet_y_800mf(weights=None)
        model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, out_features))
    elif "fc.weight" in state:
        out_features, in_features = state["fc.weight"].shape
        model = regnet_y_800mf(weights=None)
        model.fc = nn.Linear(in_features, out_features)
    else:
        raise ValueError("Cannot determine fc structure from this checkpoint.")
    model.load_state_dict(state)
    model.eval()
    return model.to(device)


def model_info(path: Path) -> str:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if "fc.1.weight" in state:
        return f"in_features={state['fc.1.weight'].shape[1]}  dropout=yes"
    return f"in_features={state['fc.weight'].shape[1]}  dropout=no"


# ── Inference & XAI ──────────────────────────────────────────────────────────
def predict(model: nn.Module, tensor: torch.Tensor, device: torch.device):
    with torch.no_grad():
        out = model(tensor.to(device)).squeeze(0)   # drop batch dim only
    if out.dim() == 0 or out.numel() == 1:
        # Legacy single-output BCE head.
        prob_fake = float(torch.sigmoid(out).item())
    else:
        # 2-class softmax head: [logit_real, logit_fake]
        prob_fake = float(torch.softmax(out, dim=-1)[1].item())
    pred = 1 if prob_fake >= 0.5 else 0
    conf = prob_fake if pred == 1 else 1.0 - prob_fake
    return pred, conf, prob_fake


def _class_score(logit: torch.Tensor, pred_class: int) -> torch.Tensor:
    """Scalar to backprop for class-discriminative XAI.

    - Single-output BCE head: use +logit for fake, -logit for real (legacy).
    - 2-class softmax head: use the class's own logit; the resulting gradient
      points toward features that increase that class's score.
    """
    if logit.dim() == 0 or logit.numel() == 1:
        return logit if pred_class == 1 else -logit
    return logit[pred_class]


def compute_saliency(model: nn.Module, tensor: torch.Tensor,
                     device: torch.device, pred_class: int) -> np.ndarray:
    inp = tensor.to(device).clone().detach().requires_grad_(True)
    with torch.enable_grad():
        logit = model(inp).squeeze()
        model.zero_grad()
        _class_score(logit, pred_class).backward()
    sal = inp.grad.abs().squeeze(0).max(dim=0).values.cpu().numpy()
    lo, hi = sal.min(), sal.max()
    return (sal - lo) / (hi - lo + 1e-8)


def compute_gradcam(model: nn.Module, tensor: torch.Tensor,
                    device: torch.device, pred_class: int) -> np.ndarray:
    target = list(model.trunk_output.children())[-1]
    activations, gradients = [None], [None]
    h1 = target.register_forward_hook(
        lambda _m, _i, out: activations.__setitem__(0, out))
    h2 = target.register_full_backward_hook(
        lambda _m, _i, gout: gradients.__setitem__(0, gout[0]))
    inp = tensor.to(device).clone().detach().requires_grad_(True)
    with torch.enable_grad():
        logit = model(inp).squeeze()
        model.zero_grad()
        _class_score(logit, pred_class).backward()
    h1.remove()
    h2.remove()
    act  = activations[0].detach()
    grad = gradients[0].detach()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=1)).squeeze().cpu().numpy()
    #cam = (weights * act).sum(dim=1).squeeze().cpu().numpy()
    lo, hi = cam.min(), cam.max()
    return (cam - lo) / (hi - lo + 1e-8)


def heatmap_overlay(heatmap: np.ndarray, base: Image.Image,
                    colormap: str = "jet", alpha: float = 0.5) -> Image.Image:
    w, h = base.size
    hm = np.array(
        Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    ) / 255.0
    colored = (cm.get_cmap(colormap)(hm)[:, :, :3] * 255).astype(np.uint8)
    return Image.blend(base.convert("RGB"), Image.fromarray(colored), alpha)


def scan_folder(folder: Path) -> list[Path]:
    return [f for f in folder.rglob("*") if f.suffix.lower() in IMG_EXTS]


# ── App ───────────────────────────────────────────────────────────────────────
PANEL = 220
PAD   = 8


class CNNApp(tk.Tk):
    def __init__(self, initial_ckpt: Path | None = None):
        super().__init__()
        self.title("CNN Deepfake Detector — XAI")
        self.resizable(False, False)

        self.device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model   = None
        self.cur_pil: Image.Image | None = None
        self.cur_label: int | None = None
        self._busy   = False
        self._cache: dict[str, list[Path]] = {}

        # YuNet face detector for GCFAS (None if model file missing)
        try:
            self._detector = build_yunet(DEFAULT_MODEL_PATH)
        except FileNotFoundError:
            self._detector = None

        self._ckpts = sorted(CNN_DIR.glob("*.pth")) + sorted(CNN_DIR.glob("*.pt"))

        # Discover data sources (fast — just existence check per folder)
        self.sources = discover_sources(DATA_DIR)

        self._build_ui()

        start = initial_ckpt or (self._ckpts[-1] if self._ckpts else None)
        if start:
            self.ckpt_var.set(start.name)
            self._load_ckpt(start)
        else:
            self._set_status("No checkpoint found in results/cnn/models/. Browse to load one.")

        if not self.sources:
            self._set_status("No data folders found in data/. Use 'Browse file' mode.")

    # ── Layout ────────────────────────────────────────────────────────────────
    def _build_ui(self):
        left = ttk.Frame(self, padding=PAD)
        left.grid(row=0, column=0, sticky="ns")

        # ── Model selector ────────────────────────────────────────────────────
        ttk.Label(left, text="Model checkpoint").grid(
            row=0, column=0, columnspan=2, sticky="w")
        self.ckpt_var = tk.StringVar()
        self.ckpt_combo = ttk.Combobox(
            left, textvariable=self.ckpt_var,
            values=[p.name for p in self._ckpts], width=22, state="readonly")
        self.ckpt_combo.grid(row=1, column=0, pady=(0, 2))
        self.ckpt_combo.bind("<<ComboboxSelected>>",
                              lambda _: self._load_ckpt(CNN_DIR / self.ckpt_var.get()))
        ttk.Button(left, text="Browse…", command=self._browse_ckpt).grid(
            row=1, column=1, padx=(4, 0))
        self.ckpt_info = ttk.Label(left, text="", foreground="gray", font=("", 8))
        self.ckpt_info.grid(row=2, column=0, columnspan=2, sticky="w", pady=(0, PAD))

        ttk.Separator(left, orient="horizontal").grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=4)

        # ── Image source ──────────────────────────────────────────────────────
        ttk.Label(left, text="Image source").grid(
            row=4, column=0, columnspan=2, sticky="w")
        self.src_mode = tk.StringVar(value="random")
        ttk.Radiobutton(left, text="Random from folder", variable=self.src_mode,
                         value="random", command=self._toggle_src).grid(
            row=5, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(left, text="Browse file", variable=self.src_mode,
                         value="browse", command=self._toggle_src).grid(
            row=6, column=0, columnspan=2, sticky="w")

        # Source dropdown — populated from discovered folders
        src_names = list(self.sources.keys())
        self.src_var = tk.StringVar(value=src_names[0] if src_names else "")
        self.src_combo = ttk.Combobox(
            left, textvariable=self.src_var,
            values=src_names, width=18,
            state="readonly" if src_names else "disabled")
        self.src_combo.grid(row=7, column=0, columnspan=2, pady=(2, 0), sticky="w")
        self.src_combo.bind("<<ComboboxSelected>>", self._on_src_changed)

        # Source label badge (auto-detected)
        self.src_label_badge = ttk.Label(left, text="", foreground="gray", font=("", 8))
        self.src_label_badge.grid(row=8, column=0, columnspan=2, sticky="w", pady=(0, 2))
        self._update_src_badge()

        # Browse folder button (adds a folder to the source list)
        ttk.Button(left, text="+ Add folder…",
                    command=self._browse_src_folder).grid(
            row=9, column=0, columnspan=2, sticky="ew", pady=(2, 0))

        self.browse_img_btn = ttk.Button(
            left, text="Browse image…", command=self._browse_img, state="disabled")
        self.browse_img_btn.grid(row=10, column=0, columnspan=2, sticky="ew",
                                  pady=(4, PAD))

        ttk.Separator(left, orient="horizontal").grid(
            row=11, column=0, columnspan=2, sticky="ew", pady=4)

        # ── Real label ────────────────────────────────────────────────────────
        ttk.Label(left, text="Real label").grid(
            row=12, column=0, columnspan=2, sticky="w")
        self.label_var = tk.StringVar(value="Unknown")
        self.label_combo = ttk.Combobox(
            left, textvariable=self.label_var,
            values=["Unknown", "Real", "Fake"], width=10, state="readonly")
        self.label_combo.grid(row=13, column=0, sticky="w", pady=(0, PAD))

        ttk.Separator(left, orient="horizontal").grid(
            row=14, column=0, columnspan=2, sticky="ew", pady=4)

        # ── Analyze button ────────────────────────────────────────────────────
        self.analyze_btn = ttk.Button(
            left, text="🔍  Analyze", command=self._on_analyze, state="disabled")
        self.analyze_btn.grid(row=15, column=0, columnspan=2, sticky="ew", pady=(0, 4))

        ttk.Label(left, text=f"Device: {self.device}",
                   foreground="gray", font=("", 8)).grid(
            row=16, column=0, columnspan=2, sticky="w", pady=(PAD, 0))

        # ── Right: image panels ───────────────────────────────────────────────
        right = ttk.Frame(self, padding=(0, PAD, PAD, PAD))
        right.grid(row=0, column=1)

        self._canvases   = []
        self._photos     = [None, None, None]
        self._canvas_ids = [None, None, None]

        for col, (title, hint) in enumerate([
            ("Original", ""),
            ("Saliency Map", "  (hot)"),
            ("Grad-CAM", "  (jet)"),
        ]):
            hdr = ttk.Frame(right)
            hdr.grid(row=0, column=col, padx=4, pady=(0, 4))
            ttk.Label(hdr, text=title, font=("", 10, "bold")).pack(side="left")
            if hint:
                ttk.Label(hdr, text=hint, foreground="gray",
                           font=("", 8)).pack(side="left")
            c = tk.Canvas(right, width=PANEL, height=PANEL,
                           bg="#1a1a1a", highlightthickness=1,
                           highlightbackground="#333")
            c.grid(row=1, column=col, padx=4)
            if col == 0:
                c.create_text(PANEL // 2, PANEL // 2,
                               text="click to analyze", fill="#555", font=("", 10))
                c.bind("<Button-1>", lambda _: self._on_analyze())
            self._canvases.append(c)

        # ── Prediction bar ────────────────────────────────────────────────────
        pred = ttk.Frame(self, padding=(PAD, 6))
        pred.grid(row=1, column=1, sticky="w")
        ttk.Label(pred, text="Prediction:", font=("", 10)).pack(side="left")
        self.lbl_pred = ttk.Label(pred, text="—", font=("", 11, "bold"), width=6)
        self.lbl_pred.pack(side="left", padx=(4, 0))
        self.lbl_conf = ttk.Label(pred, text="", font=("", 9), foreground="gray")
        self.lbl_conf.pack(side="left", padx=(2, 20))
        ttk.Label(pred, text="Real label:", font=("", 10)).pack(side="left")
        self.lbl_real = ttk.Label(pred, text="—", font=("", 11), width=8)
        self.lbl_real.pack(side="left", padx=(4, 0))
        self.lbl_verdict = ttk.Label(pred, text="", font=("", 13, "bold"), width=3)
        self.lbl_verdict.pack(side="left", padx=(8, 0))

        ttk.Separator(pred, orient="vertical").pack(side="left", fill="y", padx=12)
        ttk.Label(pred, text="Face alignment:", font=("", 10)).pack(side="left")
        self.lbl_gcfas = ttk.Label(pred, text="—", font=("", 11, "bold"), width=6)
        self.lbl_gcfas.pack(side="left", padx=(4, 0))
        self.lbl_gcfas_det = ttk.Label(pred, text="", font=("", 8), foreground="gray")
        self.lbl_gcfas_det.pack(side="left", padx=(2, 0))

        # ── Status bar ────────────────────────────────────────────────────────
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self, textvariable=self.status_var,
                   relief="sunken", anchor="w", padding=(4, 2)).grid(
            row=2, column=0, columnspan=2, sticky="ew")

        self.bind("<Return>", lambda _: self._on_analyze())
        self.bind("<space>",  lambda _: self._on_analyze())

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _set_status(self, msg: str):
        self.status_var.set(msg)
        self.update_idletasks()

    def _put_panel(self, col: int, pil: Image.Image):
        img   = pil.convert("RGB").resize((PANEL, PANEL), Image.BILINEAR)
        photo = ImageTk.PhotoImage(img)
        self._photos[col] = photo
        c = self._canvases[col]
        if self._canvas_ids[col] is not None:
            c.itemconfig(self._canvas_ids[col], image=photo)
        else:
            self._canvas_ids[col] = c.create_image(0, 0, anchor="nw", image=photo)

    def _clear_panels(self):
        for i, c in enumerate(self._canvases):
            c.delete("all")
            self._canvas_ids[i] = None
            self._photos[i] = None

    def _reset_prediction(self):
        self.lbl_pred.config(text="—", foreground="black")
        self.lbl_conf.config(text="")
        self.lbl_real.config(text="—")
        self.lbl_verdict.config(text="")
        self.lbl_gcfas.config(text="—", foreground="black")
        self.lbl_gcfas_det.config(text="")

    def _update_src_badge(self):
        name = self.src_var.get()
        if name in self.sources:
            _, lbl = self.sources[name]
            tag = f"auto-label: {CLASSES[lbl]}" if lbl is not None else "auto-label: Unknown"
            self.src_label_badge.config(text=tag)
        else:
            self.src_label_badge.config(text="")

    def _toggle_src(self):
        is_random = self.src_mode.get() == "random"
        self.src_combo.config(state="readonly" if is_random and self.sources else "disabled")
        self.browse_img_btn.config(state="disabled" if is_random else "normal")

    def _on_src_changed(self, _event=None):
        self._update_src_badge()
        # Sync label dropdown with auto-detected label
        name = self.src_var.get()
        if name in self.sources:
            _, lbl = self.sources[name]
            self.label_var.set(CLASSES[lbl] if lbl is not None else "Unknown")

    # ── Checkpoint loading ────────────────────────────────────────────────────
    def _browse_ckpt(self):
        p = filedialog.askopenfilename(
            title="Select CNN checkpoint",
            filetypes=[("PyTorch checkpoint", "*.pt *.pth"), ("All files", "*.*")],
            initialdir=str(CNN_DIR),
        )
        if p:
            path = Path(p)
            if path.name not in [c.name for c in self._ckpts]:
                self._ckpts.append(path)
                self.ckpt_combo["values"] = [c.name for c in self._ckpts]
            self.ckpt_var.set(path.name)
            self._load_ckpt(path)

    def _load_ckpt(self, path: Path):
        self._set_status(f"Loading {path.name}…")
        self.analyze_btn.config(state="disabled")
        try:
            self.model = load_model(path, self.device)
            self.ckpt_info.config(text=model_info(path))
            self._set_status(f"Loaded {path.name}")
            self.analyze_btn.config(state="normal")
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))
            self._set_status("Failed to load checkpoint.")

    # ── Source / image picking ────────────────────────────────────────────────
    def _browse_src_folder(self):
        """Let the user add any folder to the source dropdown."""
        p = filedialog.askdirectory(title="Select image folder", initialdir=str(DATA_DIR))
        if not p:
            return
        folder = Path(p)
        name = folder.name
        lbl  = infer_label(name)
        self.sources[name] = (folder, lbl)
        self.src_combo["values"] = list(self.sources.keys())
        self.src_combo.config(state="readonly")
        self.src_var.set(name)
        self._update_src_badge()
        self.label_var.set(CLASSES[lbl] if lbl is not None else "Unknown")
        self._set_status(f"Added source: {name}")

    def _browse_img(self):
        p = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        if p:
            self.cur_pil   = Image.open(p).convert("RGB")
            self.cur_label = None
            self.label_var.set("Unknown")
            self._clear_panels()
            self._put_panel(0, self.cur_pil)
            self._set_status(f"Loaded: {Path(p).name}")

    # ── Analysis ──────────────────────────────────────────────────────────────
    def _on_analyze(self):
        if self.model is None or self._busy:
            return

        if self.src_mode.get() == "browse":
            if self.cur_pil is None:
                self._set_status("Browse an image first.")
                return
            lv = self.label_var.get()
            self.cur_label = CLASSES.index(lv) if lv in CLASSES else None
            self._run_worker(pil=self.cur_pil, true_label=self.cur_label)
            return

        # ── Random mode: pick + scan in background ────────────────────────────
        src_name = self.src_var.get()
        if not src_name or src_name not in self.sources:
            self._set_status("Select a data source first.")
            return
        folder, auto_label = self.sources[src_name]
        if not folder.exists():
            self._set_status(f"Folder not found: {folder}")
            return

        self._busy = True
        self.analyze_btn.config(state="disabled")
        self._clear_panels()
        self._reset_prediction()

        model, device, cache = self.model, self.device, self._cache

        # Show a "loading…" placeholder on the first panel
        self._canvases[0].create_text(
            PANEL // 2, PANEL // 2,
            text=f"scanning {src_name}…" if src_name not in cache else "loading…",
            fill="#888", font=("", 10))
        self._set_status(
            f"Scanning {src_name} for images…" if src_name not in cache
            else f"Picking random image from {src_name}…")

        def worker():
            try:
                # Scan folder on first use (background — UI stays responsive)
                if src_name not in cache:
                    found = scan_folder(folder)
                    cache[src_name] = found
                    self.after(0, self._set_status,
                               f"Found {len(found)} images in {src_name}. Analyzing…")

                imgs = cache[src_name]
                if not imgs:
                    self.after(0, self._on_error, f"No images found in {folder}")
                    return

                img_path = random.choice(imgs)
                pil = Image.open(img_path).convert("RGB")

                # Show original in the UI while XAI runs
                self.after(0, self._show_original, pil, auto_label, img_path.name)

                self._run_xai(pil, auto_label, model, device)
            except Exception as exc:
                self.after(0, self._on_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _run_worker(self, pil: Image.Image, true_label: int | None):
        """Spawn XAI worker for a pre-loaded PIL image (browse mode)."""
        self._busy = True
        self.analyze_btn.config(state="disabled")
        self._clear_panels()
        self._reset_prediction()
        self._put_panel(0, pil)
        self._set_status("Running saliency & Grad-CAM…")
        model, device = self.model, self.device

        def worker():
            try:
                self._run_xai(pil, true_label, model, device)
            except Exception as exc:
                self.after(0, self._on_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _run_xai(self, pil: Image.Image, true_label: int | None,
                 model: nn.Module, device: torch.device):
        """Must run in a background thread. Computes all XAI and fires _on_done."""
        tensor       = INFER_TRANSFORM(pil).unsqueeze(0)
        orig_display = tensor_to_pil(tensor.squeeze(0))

        pred, conf, prob_fake = predict(model, tensor, device)
        sal_map = compute_saliency(model, tensor, device, pred)
        cam_map = compute_gradcam(model, tensor, device, pred)

        sal_img = heatmap_overlay(sal_map, orig_display, colormap="hot", alpha=0.55)
        cam_img = heatmap_overlay(cam_map, orig_display, colormap="jet", alpha=0.55)

        # Grad-CAM Face Alignment Score — run on original PIL for best detection
        gcfas_result = None
        if self._detector is not None:
            try:
                gcfas_result = grad_cam_face_score(cam_map, pil, self._detector)
            except Exception:
                pass

        self.after(0, self._on_done,
                   pred, conf, prob_fake, true_label, sal_img, cam_img, gcfas_result)

    # ── UI callbacks (main thread) ────────────────────────────────────────────
    def _show_original(self, pil: Image.Image, auto_label: int | None, filename: str = ""):
        """Show the picked image immediately while XAI is still running."""
        self._clear_panels()
        self._put_panel(0, pil)
        if auto_label is not None:
            self.label_var.set(CLASSES[auto_label])
        self._set_status(
            f"{'  ' + filename if filename else ''}  — running saliency & Grad-CAM…")

    def _on_done(self, pred, conf, prob_fake, true_label, sal_img, cam_img, gcfas_result):
        self._put_panel(1, sal_img)
        self._put_panel(2, cam_img)

        pred_color = "#c0392b" if pred == 1 else "#27ae60"
        self.lbl_pred.config(text=CLASSES[pred], foreground=pred_color)
        self.lbl_conf.config(
            text=f"({conf * 100:.1f}% conf  |  P(fake) = {prob_fake * 100:.1f}%)")

        if true_label is not None:
            self.lbl_real.config(text=CLASSES[true_label])
            correct = pred == true_label
            self.lbl_verdict.config(
                text="✓" if correct else "✗",
                foreground="#27ae60" if correct else "#c0392b")
        else:
            self.lbl_real.config(text="Unknown")
            self.lbl_verdict.config(text="")

        # GCFAS display
        if gcfas_result is not None:
            score = gcfas_result.score
            # Colour: green ≥ 0.6, orange 0.4–0.6, red < 0.4
            color = "#27ae60" if score >= 0.6 else ("#e67e22" if score >= 0.4 else "#c0392b")
            det_tag = "(face ✓)" if gcfas_result.face_detected else "(fallback)"
            self.lbl_gcfas.config(text=f"{score:.2f}", foreground=color)
            self.lbl_gcfas_det.config(text=det_tag)
        elif self._detector is None:
            self.lbl_gcfas.config(text="n/a", foreground="gray")
            self.lbl_gcfas_det.config(text="(no YuNet)")

        self._set_status("Done.  Press Enter / Space or click Original panel for another.")
        self.analyze_btn.config(state="normal")
        self._busy = False

    def _on_error(self, msg: str):
        messagebox.showerror("Error", msg)
        self._set_status("Failed.")
        self.analyze_btn.config(state="normal")
        self._busy = False


# ── Entry point ───────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="CNN XAI — Saliency & Grad-CAM viewer.")
    p.add_argument("--checkpoint", "-c", type=Path, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = CNNApp(initial_ckpt=args.checkpoint)
    app.mainloop()
