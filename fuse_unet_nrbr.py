"""
Fuse NRBR into the **cloud class only**. Sky stays U-Net softmax.

  p_sky  = softmax[sky]          (unchanged; no NRBR)
  p_cloud = softmax[cloud]
  c      = NRBR → cloud-likeness ∈ [0, 1]
  c'     = sun-glare correction near clouded sun (optional)
  cloud_fused = p_cloud^α * (c')^(1-α)   # geometric fuse on cloud channel only

Outside the disk → 0. Figures only (no .npy).

  python fuse_unet_nrbr.py --list output/predict_soft_50/sample_list.txt --alpha 0.5
  python fuse_unet_nrbr.py --list output/predict_soft_50/sample_list.txt \\
      --out-dir output/fuse_unet_nrbr_sun_50
"""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from disk_mask import train_valid_mask, zero_outside_fisheye
from evaluate_unet import load_model
from segment_nrbr import LABEL_CLOUD, LABEL_SKY, SKY_NRBR_MIN, nrbr_map
from sun_glare_correct import (
    DEFAULT_R0,
    DEFAULT_R1,
    correct_cloud_likeness,
    is_sun_clouded,
    load_folder_times,
    resolve_time,
    sun_xy,
)

ROOT = Path(__file__).resolve().parent
RIGA_CKPT = ROOT / "output" / "checkpoints_seq_riga_ft" / "unet_best.pt"
SEQ_CKPT = ROOT / "output" / "checkpoints_seq" / "unet_best.pt"
DEFAULT_CKPT = RIGA_CKPT if RIGA_CKPT.is_file() else SEQ_CKPT
DEFAULT_LIST = ROOT / "output" / "predict_soft_50" / "sample_list.txt"
DEFAULT_OUT = ROOT / "output" / "fuse_unet_nrbr_riga_ft_50"
DEFAULT_TAU_LO = -0.3
EPS = 1e-6


def load_rgb64(path: Path) -> np.ndarray:
    rgb = zero_outside_fisheye(np.array(Image.open(path).convert("RGB"), dtype=np.uint8))
    if rgb.shape[:2] != (64, 64):
        rgb = np.array(Image.fromarray(rgb).resize((64, 64), Image.BILINEAR), dtype=np.uint8)
        rgb = zero_outside_fisheye(rgb)
    return rgb


def nrbr_to_cloud_likeness(
    nrbr: np.ndarray,
    *,
    tau: float = SKY_NRBR_MIN,
    tau_lo: float = DEFAULT_TAU_LO,
) -> np.ndarray:
    """Map NRBR → c ∈ [0,1]: clear sky (high NRBR) → 0, thick cloud (low NRBR) → 1."""
    denom = float(tau - tau_lo)
    if abs(denom) < 1e-9:
        raise ValueError("tau and tau_lo must differ")
    c = (tau - nrbr) / denom
    return np.clip(c, 0.0, 1.0).astype(np.float32)


def alpha_from_sky_gate(
    c: np.ndarray,
    *,
    alpha_hi: float = 0.8,
    alpha_lo: float = 0.2,
    sky_gate: float = 0.8,
) -> np.ndarray:
    """α stays ``alpha_hi`` until NRBR sky-likeness ``1-c`` ≥ ``sky_gate``, then lerp to ``alpha_lo``."""
    s = 1.0 - np.clip(np.asarray(c, dtype=np.float32), 0.0, 1.0)
    span = max(1.0 - float(sky_gate), 1e-6)
    t = np.clip((s - float(sky_gate)) / span, 0.0, 1.0)
    return (float(alpha_hi) + t * (float(alpha_lo) - float(alpha_hi))).astype(np.float32)


def geometric_fuse(p: np.ndarray, c: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    """score = p^α * c^(1-α) with floor EPS. α may be a scalar or a per-pixel map."""
    p_ = np.maximum(p, EPS)
    c_ = np.maximum(c, EPS)
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    return np.exp(a * np.log(p_) + (1.0 - a) * np.log(c_)).astype(np.float32)


def predict_sky_cloud(
    model: torch.nn.Module,
    rgb: np.ndarray,
    device: torch.device,
    disk_margin: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (p_sky, p_cloud, valid). Void / outside disk → 0."""
    x = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        logits = model(x.to(device))
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.float32)
    valid = train_valid_mask(rgb.shape[:2], margin=disk_margin)
    p_sky = probs[LABEL_SKY].copy()
    p_cloud = probs[LABEL_CLOUD].copy()
    p_sky[~valid] = 0.0
    p_cloud[~valid] = 0.0
    return p_sky, p_cloud, valid


def _mark_sun(ax, sun_rc: tuple[int, int] | None, clouded: bool | None) -> None:
    if sun_rc is None:
        return
    sr, sc = sun_rc
    color = "#ff6600" if clouded else "#ffdd00"
    ax.plot(sc, sr, marker="+", markersize=10, markeredgewidth=1.5, color=color)


def save_figure(
    out_path: Path,
    rgb: np.ndarray,
    p_sky: np.ndarray,
    p_cloud: np.ndarray,
    c: np.ndarray,
    c_corr: np.ndarray,
    w_sun: np.ndarray | None,
    cloud_fused: np.ndarray,
    valid: np.ndarray,
    title: str,
    alpha: float,
    *,
    sun_rc: tuple[int, int] | None = None,
    clouded: bool | None = None,
    c_ref: float | None = None,
    sun_correct: bool = True,
) -> None:
    if sun_correct:
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), dpi=120)
        axes[0, 0].imshow(rgb)
        axes[0, 0].set_title("RGB")
        _mark_sun(axes[0, 0], sun_rc, clouded)

        im_p = axes[0, 1].imshow(np.where(valid, p_cloud, np.nan), vmin=0, vmax=1, cmap="viridis")
        axes[0, 1].set_title("U-Net P(cloud)")
        fig.colorbar(im_p, ax=axes[0, 1], fraction=0.046, pad=0.04)
        _mark_sun(axes[0, 1], sun_rc, clouded)

        im_c = axes[0, 2].imshow(np.where(valid, c, np.nan), vmin=0, vmax=1, cmap="viridis")
        axes[0, 2].set_title("c = NRBR (raw)")
        fig.colorbar(im_c, ax=axes[0, 2], fraction=0.046, pad=0.04)
        _mark_sun(axes[0, 2], sun_rc, clouded)

        if w_sun is not None:
            im_w = axes[1, 0].imshow(np.where(valid, w_sun, np.nan), vmin=0, vmax=1, cmap="magma")
            occ = "clouded" if clouded else "clean" if clouded is False else "?"
            axes[1, 0].set_title(f"sun weight w  ({occ})")
            fig.colorbar(im_w, ax=axes[1, 0], fraction=0.046, pad=0.04)
            _mark_sun(axes[1, 0], sun_rc, clouded)
        else:
            axes[1, 0].imshow(rgb)
            axes[1, 0].set_title("no sun pos")
            axes[1, 0].axis("off")

        ref_s = f"  c_ref={c_ref:.2f}" if c_ref is not None else ""
        im_cc = axes[1, 1].imshow(np.where(valid, c_corr, np.nan), vmin=0, vmax=1, cmap="viridis")
        axes[1, 1].set_title(f"c' corrected{ref_s}")
        fig.colorbar(im_cc, ax=axes[1, 1], fraction=0.046, pad=0.04)
        _mark_sun(axes[1, 1], sun_rc, clouded)

        im_f = axes[1, 2].imshow(np.where(valid, cloud_fused, np.nan), vmin=0, vmax=1, cmap="viridis")
        axes[1, 2].set_title(f"fused p_c^{alpha:.2f}·(c')^{1 - alpha:.2f}")
        fig.colorbar(im_f, ax=axes[1, 2], fraction=0.046, pad=0.04)
        _mark_sun(axes[1, 2], sun_rc, clouded)
    else:
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), dpi=120)
        axes[0, 0].imshow(rgb)
        axes[0, 0].set_title("RGB")

        im_s = axes[0, 1].imshow(np.where(valid, p_sky, np.nan), vmin=0, vmax=1, cmap="viridis")
        axes[0, 1].set_title("U-Net P(sky) — no NRBR")
        fig.colorbar(im_s, ax=axes[0, 1], fraction=0.046, pad=0.04)

        im_p = axes[0, 2].imshow(np.where(valid, p_cloud, np.nan), vmin=0, vmax=1, cmap="viridis")
        axes[0, 2].set_title("U-Net P(cloud)")
        fig.colorbar(im_p, ax=axes[0, 2], fraction=0.046, pad=0.04)

        im_c = axes[1, 0].imshow(np.where(valid, c, np.nan), vmin=0, vmax=1, cmap="viridis")
        axes[1, 0].set_title("c = NRBR→cloud-likeness")
        fig.colorbar(im_c, ax=axes[1, 0], fraction=0.046, pad=0.04)

        im_f = axes[1, 1].imshow(np.where(valid, cloud_fused, np.nan), vmin=0, vmax=1, cmap="viridis")
        axes[1, 1].set_title(f"cloud only: p_c^{alpha:.2f}·c^{1 - alpha:.2f}")
        fig.colorbar(im_f, ax=axes[1, 1], fraction=0.046, pad=0.04)

        product = (p_cloud * c).astype(np.float32)
        product[~valid] = 0.0
        im_m = axes[1, 2].imshow(np.where(valid, product, np.nan), vmin=0, vmax=1, cmap="viridis")
        axes[1, 2].set_title("cloud only: plain p_c·c")
        fig.colorbar(im_m, ax=axes[1, 2], fraction=0.046, pad=0.04)

    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = BytesIO()
    fig.savefig(buf, bbox_inches="tight", format="png")
    out_path.write_bytes(buf.getvalue())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fuse NRBR into U-Net cloud class only (sky unchanged)"
    )
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--list", type=str, default=str(DEFAULT_LIST))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--alpha", type=float, default=0.7, help="Weight on U-Net cloud in fuse")
    parser.add_argument("--tau", type=float, default=SKY_NRBR_MIN, help="NRBR clear-sky threshold")
    parser.add_argument("--tau-lo", type=float, default=DEFAULT_TAU_LO, help="NRBR thick-cloud end")
    parser.add_argument("--sun-r0", type=float, default=DEFAULT_R0, help="Sun glare core radius (px)")
    parser.add_argument("--sun-r1", type=float, default=DEFAULT_R1, help="Annulus outer radius for c_ref (px)")
    parser.add_argument(
        "--sun-smooth",
        action="store_true",
        help="Enable cosine fade r0→r1 (default: hard disk, no smooth)",
    )
    parser.add_argument(
        "--no-sun-correct",
        action="store_true",
        help="Disable clouded-sun NRBR glare correction",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=str(ROOT / "output" / "dataset_seq"),
        help="Curated dataset (for approved_manifest times)",
    )
    args = parser.parse_args()

    paths = [
        Path(ln.strip())
        for ln in Path(args.list).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not paths:
        raise SystemExit(f"No paths in {args.list}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, disk_margin, _ = load_model(Path(args.checkpoint), device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = Path(args.dataset_dir)
    images_root = dataset_dir / "images"
    folder_times = load_folder_times(dataset_dir)
    sun_correct = not args.no_sun_correct

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Fusion: CLOUD class only | sky = U-Net P(sky) unchanged")
    print(f"alpha={args.alpha}  tau={args.tau}  tau_lo={args.tau_lo}")
    if sun_correct:
        mode = "smooth" if args.sun_smooth else "hard"
        print(f"Sun glare correct: ON ({mode})  r0={args.sun_r0}  r1={args.sun_r1}")
    else:
        print("Sun glare correct: OFF")
    print(f"Images: {len(paths)} → {out_dir}")

    n_clouded = 0
    n_clean = 0
    n_no_sun = 0
    for path in tqdm(paths, desc="Fuse cloud", unit="img"):
        rgb = load_rgb64(path)
        p_sky, p_cloud, valid = predict_sky_cloud(model, rgb, device, disk_margin)
        nrbr = nrbr_map(rgb).astype(np.float32)
        c = nrbr_to_cloud_likeness(nrbr, tau=args.tau, tau_lo=args.tau_lo)
        c[~valid] = 0.0

        sun_rc: tuple[int, int] | None = None
        clouded: bool | None = None
        c_ref: float | None = None
        w_sun: np.ndarray | None = None
        c_corr = c

        if sun_correct:
            t = resolve_time(path, folder_times=folder_times, images_root=images_root)
            if t is not None:
                sun_rc = sun_xy(t)
                clouded = is_sun_clouded(rgb, sun_rc[0], sun_rc[1], sun_radius=args.sun_r0)
                if clouded:
                    n_clouded += 1
                else:
                    n_clean += 1
                c_corr, w_sun, c_ref = correct_cloud_likeness(
                    c,
                    p_cloud,
                    sun_rc[0],
                    sun_rc[1],
                    clouded,
                    valid=valid,
                    r0=args.sun_r0,
                    r1=args.sun_r1,
                    smooth=args.sun_smooth,
                )
            else:
                n_no_sun += 1
                w_sun = np.zeros(c.shape, dtype=np.float32)

        cloud_fused = geometric_fuse(p_cloud, c_corr, args.alpha)
        cloud_fused[~valid] = 0.0

        try:
            rel = path.relative_to(images_root)
            stem = rel.with_suffix("").as_posix().replace("/", "_")
            if sun_correct:
                occ = (
                    "clouded"
                    if clouded
                    else "clean"
                    if clouded is False
                    else "no-time"
                )
                title = f"{rel.as_posix()} — cloud fuse + sun glare ({occ})"
            else:
                title = f"{rel.as_posix()} — NRBR fuse on CLOUD only (sky untouched)"
        except ValueError:
            stem = path.stem
            title = f"{path.name} — NRBR cloud fuse"

        save_figure(
            out_dir / f"{stem}_fuse.png",
            rgb,
            p_sky,
            p_cloud,
            c,
            c_corr,
            w_sun,
            cloud_fused,
            valid,
            title=title,
            alpha=args.alpha,
            sun_rc=sun_rc,
            clouded=clouded,
            c_ref=c_ref,
            sun_correct=sun_correct,
        )

    print(f"Done: {out_dir} ({len(paths)} PNGs, no npy)")
    if sun_correct:
        print(f"  sun: clouded={n_clouded}  clean={n_clean}  no-time={n_no_sun}")


if __name__ == "__main__":
    main()
