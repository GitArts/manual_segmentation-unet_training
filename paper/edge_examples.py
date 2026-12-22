"""Example figure: edges inside clouds at three Gaussian scales.

Rows are test images. Columns: photo, scored area, then for each sigma the
edge strength of the photo, the U-Net and Seg+NRBR (both NRBR mappings).
Each edge panel is scaled to its own maximum inside the scored area.

  python paper/edge_examples.py
"""
from __future__ import annotations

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
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CENTERS, CKPT, DATA, disk_for, maps_for  # noqa: E402
from edge_agreement import OUT, erode_px, SIGMAS, gradient, gray, scores, three_class  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from unet_model import UNet64  # noqa: E402

ITEMS = [
    ("Skippd", "20170516104630"),
    ("Skippd", "20170516144850"),
    ("Skippd", "20170516062900"),
    ("Riga", "sky_20260724_133123"),
    ("Riga", "sky_20260811_182055"),
]
COLS = [("photo", "photo"), ("unet", "U-Net"), ("seg_nrbr_half", "Seg+NRBR\n(1-NRBR)/2"), ("seg_nrbr_fuse", "Seg+NRBR\nfuse map")]


def main() -> None:
    # optional: python paper/edge_examples.py 0      -> only those sigmas
    sigmas = tuple(float(a) for a in sys.argv[1:]) or SIGMAS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    ncol = 2 + len(sigmas) * len(COLS)
    fig, ax = plt.subplots(len(ITEMS), ncol, figsize=(1.55 * ncol, 1.75 * len(ITEMS) + 0.6))
    for r, (camera, stem) in enumerate(ITEMS):
        rgb = np.array(Image.open(DATA / camera / "test" / "images" / f"{stem}.png").convert("RGB"))
        mask = np.array(Image.open(DATA / camera / "test" / "masks" / f"{stem}.png"))
        mask = three_class(mask[..., 0] if mask.ndim == 3 else mask)
        cy, cx = CENTERS[camera]
        ys, xs = np.arange(64)[:, None], np.arange(64)[None, :]
        disk = disk_for(mask, np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2))
        regions = {s: binary_erosion(mask == LABEL_CLOUD, iterations=erode_px(s)) & disk for s in sigmas}
        region = regions[sigmas[0]]
        x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
        with torch.no_grad():
            prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
        maps = maps_for(rgb, prob)
        maps["photo"] = gray(rgb)

        ax[r, 0].imshow(rgb)
        ax[r, 0].set_ylabel(f"{camera}\n{stem[-15:]}", fontsize=7)
        shade = rgb.copy()
        shade[~region] = (shade[~region] * 0.25).astype(np.uint8)
        ax[r, 1].imshow(shade)  # area at the smallest sigma
        c = 2
        for sigma in sigmas:
            region = regions[sigma]
            gp = gradient(maps["photo"], sigma)
            for key, label in COLS:
                g = gradient(maps[key], sigma)
                mag = np.hypot(*g)
                top = (np.nanmax(np.where(region, mag, np.nan)) if region.any() else 0) or 1.0
                ax[r, c].imshow(np.where(region, mag, np.nan), cmap="magma", vmin=0, vmax=top)
                if key != "photo" and region.any():
                    ax[r, c].text(1, 62, f"{scores(gp, g, region)[1]:.2f}", color="white", fontsize=7,
                                  bbox=dict(facecolor="black", alpha=0.6, pad=1, linewidth=0))
                if r == 0:
                    ax[r, c].set_title(f"σ={sigma}\n{label}", fontsize=7)
                c += 1
    ax[0, 0].set_title("photo", fontsize=8)
    ax[0, 1].set_title("scored area", fontsize=8)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("Edge strength inside clouds (Gaussian + Sobel). Number = dir_corr with the photo edges. Area shrunk by 2+2σ px.", fontsize=9)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    name = "edge_examples_scales.png" if sigmas == SIGMAS else f"edge_examples_sigma_{'_'.join(str(s) for s in sigmas)}.png"
    (OUT / name).write_bytes(buf.getvalue())
    plt.close(fig)
    print(OUT / name)


if __name__ == "__main__":
    main()
