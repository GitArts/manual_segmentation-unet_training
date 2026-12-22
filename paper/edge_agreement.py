"""Do the edges inside clouds in the photo also appear in each cloud map?

For every test image (Seg_dataset, SKIPP'D + Riga):
  1. Smooth with a Gaussian (sigma 0.5, 1 and 2 px, one score per scale), then Sobel -> gradient (gx, gy)
     for the grayscale photo and for each continuous map.
  2. Keep only the inside of clouds: hand-labelled cloud, shrunk by 2 + 2*sigma px
     (erode_px) so the cloud/sky border (which every map has) does not reach the
     scored pixels through the blur. An image counts at a scale only if at least
     MIN_PX pixels are left, so the image count differs per scale.
     Masks are read as three classes (see three_class): clouded sun counts as
     cloud, clear sun as sky. The sun area is not removed or enlarged.
  3. Compare the photo's edges with the map's edges there:
       mag_corr   Pearson correlation of gradient magnitude
                  (are edges in the same places?)
       dir_corr   correlation of the gradient vectors, sign ignored
                  sum|g_photo . g_map| / sqrt(sum|g_photo|^2 * sum|g_map|^2)
                  (same places AND same direction?)
     Both are scale-free, so a map does not need the photo's brightness.

Mean over images, bootstrap 95% interval, paired Wilcoxon test against the
U-Net. Also saves example figures.

Note: every map is computed from the same photo. A high score means the map
keeps the photo's structure inside clouds, not that the structure is the
true thickness. The thickness pairs test that part.

  python paper/edge_agreement.py
"""
from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter, sobel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CENTERS, CKPT, DATA, METHODS, disk_for, maps_for, wilcoxon_p  # noqa: E402
from segment_nrbr import LABEL_CLOUD, LABEL_SKY, LABEL_SUN, LABEL_SUN_CLOUDED, LABEL_VOID  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "paper_metrics" / "edge_agreement"
SIGMAS = (0.0, 0.5, 1.0, 2.0)  # 0 = no blur, plain Sobel
EXAMPLE_SIGMA = 1.0
ERODE = 2  # base margin; the margin used is erode_px(sigma) = ERODE + 2*sigma
MIN_PX = 40
NAMES = (*METHODS, "gray_photo")
N_BOOT = 2000
N_EXAMPLES = 6
SHOW = ("unet", "seg_nrbr_half", "nrbr_cont_half")


def erode_px(sigma: float) -> int:
    return int(round(ERODE + 2 * sigma))


def gradient(img: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    smooth = gaussian_filter(img.astype(np.float64), sigma)
    return sobel(smooth, axis=1), sobel(smooth, axis=0)


def three_class(mask: np.ndarray) -> np.ndarray:
    """void / sky / cloud only: clouded sun -> cloud, clear sun -> sky."""
    out = mask.copy()
    out[mask == LABEL_SUN_CLOUDED] = LABEL_CLOUD
    out[mask == LABEL_SUN] = LABEL_SKY
    assert set(np.unique(out)) <= {LABEL_VOID, LABEL_SKY, LABEL_CLOUD}, np.unique(out)
    return out


def gray(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float64) / 255.0
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def scores(gp: tuple, gm: tuple, region: np.ndarray) -> tuple[float, float]:
    px, py = gp[0][region], gp[1][region]
    mx, my = gm[0][region], gm[1][region]
    mag_p, mag_m = np.hypot(px, py), np.hypot(mx, my)
    if mag_m.std() < 1e-9 or mag_p.std() < 1e-9:
        mag = 0.0
    else:
        mag = float(np.corrcoef(mag_p, mag_m)[0, 1])
    denom = np.sqrt((mag_p ** 2).sum() * (mag_m ** 2).sum())
    direc = float(np.abs(px * mx + py * my).sum() / denom) if denom > 0 else 0.0
    return mag, direc


def boot(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def save_example(path: Path, rgb, region, gp, grads, title: str) -> None:
    cols = 2 + len(SHOW)
    fig, ax = plt.subplots(2, cols, figsize=(2.6 * cols, 5.4))
    ax[0, 0].imshow(rgb)
    ax[0, 0].set_title("photo")
    ax[1, 0].imshow(region, cmap="gray")
    ax[1, 0].set_title("scored region")
    mag_p = np.where(region, np.hypot(*gp), np.nan)
    ax[0, 1].imshow(mag_p, cmap="magma")
    ax[0, 1].set_title("photo edges")
    ax[1, 1].axis("off")
    for k, name in enumerate(SHOW, start=2):
        m, g = grads[name]
        ax[0, k].imshow(m, vmin=0, vmax=1)
        ax[0, k].set_title(name, fontsize=9)
        ax[1, k].imshow(np.where(region, np.hypot(*g), np.nan), cmap="magma")
        ax[1, k].set_title(f"{name} edges", fontsize=9)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    path.write_bytes(buf.getvalue())
    plt.close(fig)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []  # one per scored image
    for camera, (cy, cx) in CENTERS.items():
        ys = np.arange(64)[:, None]
        xs = np.arange(64)[None, :]
        dist = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
        for img_path in sorted((DATA / camera / "test" / "images").glob("*.png")):
            stem = img_path.stem
            rgb = np.array(Image.open(img_path).convert("RGB"))
            mask = np.array(Image.open(DATA / camera / "test" / "masks" / f"{stem}.png"))
            mask = three_class(mask[..., 0] if mask.ndim == 3 else mask)
            cloud = mask == LABEL_CLOUD
            disk = disk_for(mask, dist)
            regions = {s: binary_erosion(cloud, iterations=erode_px(s)) & disk for s in SIGMAS}
            regions = {s: r for s, r in regions.items() if r.sum() >= MIN_PX}
            if not regions:
                continue
            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
            maps = maps_for(rgb, prob)
            photo = gray(rgb)
            maps["gray_photo"] = photo  # ceiling: the photo itself scores 1
            row = {"camera": camera, "stem": stem,
                   "n_px": {str(s): int(r.sum()) for s, r in regions.items()}}
            for name in NAMES:
                row[name] = {}
            grads = {}
            for sigma, region_s in regions.items():
                gp_s = gradient(photo, sigma)
                for name in NAMES:
                    g = gradient(maps[name], sigma)
                    row[name][str(sigma)] = scores(gp_s, g, region_s)
                    if sigma == EXAMPLE_SIGMA:
                        grads[name] = (maps[name], g)
                if sigma == EXAMPLE_SIGMA:
                    gp, region = gp_s, region_s
            rows.append(row)
            if EXAMPLE_SIGMA in regions and (len(rows) <= N_EXAMPLES or len(rows) % 40 == 0):
                es = str(EXAMPLE_SIGMA)
                txt = "  ".join(f"{n}: mag {row[n][es][0]:.2f} dir {row[n][es][1]:.2f}" for n in SHOW)
                save_example(OUT / f"example_{camera}_{stem}.png", rgb, region, gp, grads, f"{camera} {stem}\n{txt}")

    summary: dict = {"sigmas": list(SIGMAS), "erode_px": {str(s): erode_px(s) for s in SIGMAS},
                     "n_images": len(rows), "n_images_by_sigma": {}, "by_sigma": {}}
    print(f"scored images: {len(rows)}  (SKIPP'D {sum(r['camera'] == 'Skippd' for r in rows)}, "
          f"Riga {sum(r['camera'] == 'Riga' for r in rows)})")
    for sigma in SIGMAS:
        print_scale(rows, str(sigma), summary, rng)
    (OUT / "edge_agreement.json").write_text(json.dumps({"summary": summary, "per_image": rows}, indent=1), encoding="utf-8")
    print(OUT)


def print_scale(rows: list[dict], sk: str, summary: dict, rng: np.random.Generator) -> None:
    rows = [r for r in rows if sk in r["unet"]]
    summary["by_sigma"][sk] = {}
    summary["n_images_by_sigma"][sk] = len(rows)
    print(f"\nsigma = {sk} px, margin {erode_px(float(sk))} px, {len(rows)} images")
    print(f"{'method':16s} {'mag_corr':>8s} {'95% CI':>16s} {'dir_corr':>9s} {'95% CI':>16s}  vs U-Net (dir)")
    ref = np.array([r["unet"][sk][1] for r in rows])
    for name in NAMES:
        mag = np.array([r[name][sk][0] for r in rows])
        dirc = np.array([r[name][sk][1] for r in rows])
        entry = {
            "mag_corr": float(mag.mean()), "mag_ci95": boot(mag, rng),
            "dir_corr": float(dirc.mean()), "dir_ci95": boot(dirc, rng),
        }
        extra = ""
        if name != "unet":
            entry["dir_better_than_unet"] = int((dirc > ref).sum())
            entry["dir_wilcoxon_p"] = wilcoxon_p(dirc, ref)
            extra = f"  better on {entry['dir_better_than_unet']}/{len(rows)}, p={entry['dir_wilcoxon_p']:.2g}"
        summary["by_sigma"][sk][name] = entry
        print(f"{name:16s} {entry['mag_corr']:8.3f} [{entry['mag_ci95'][0]:.3f}, {entry['mag_ci95'][1]:.3f}] "
              f"{entry['dir_corr']:9.3f} [{entry['dir_ci95'][0]:.3f}, {entry['dir_ci95'][1]:.3f}]{extra}")


if __name__ == "__main__":
    main()
