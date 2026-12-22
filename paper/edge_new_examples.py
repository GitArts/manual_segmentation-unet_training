"""Figure: old NRBR fuse map vs new two-branch (position-corrected) map.

Rows: test images, picked from edge_agreement_new.json at sigma = 1:
the 3 largest drops in edge agreement (new - old), 2 typical (median), and
the largest gain. Columns: photo, scored area, old map, new map, then the edge
strength (Gaussian sigma 1 + Sobel) inside the scored area for the photo,
the old map and the new map, with dir_corr in each map edge panel.

  python paper/edge_new_examples.py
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
from PIL import Image
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CENTERS, DATA, disk_for, maps_for  # noqa: E402
from edge_agreement import erode_px, gradient, gray, scores, three_class  # noqa: E402
from edge_agreement_new import K, OUT  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from two_branch_pos import clear_sky_profile, two_branch_pos  # noqa: E402

SIGMA = 1.0


def main() -> None:
    per = json.loads((OUT / "edge_agreement_new.json").read_text(encoding="utf-8"))["per_image"]
    sk = str(SIGMA)
    rs = [r for r in per if sk in r["unet"]]
    rs.sort(key=lambda r: r["two_branch_pos"][sk][1] - r["nrbr_cont_fuse"][sk][1])
    mid = len(rs) // 2
    picks = [("big drop", r) for r in rs[:3]] + [("typical", r) for r in rs[mid: mid + 2]] + [("gain", rs[-1])]
    profs = {c: clear_sky_profile(c) for c in CENTERS}

    cols = ["photo", "scored area", "old map\n(NRBR fuse)", "new map\n(two-branch pos.)",
            "photo edges", "old map edges", "new map edges"]
    fig, ax = plt.subplots(len(picks), len(cols), figsize=(1.9 * len(cols), 2.0 * len(picks) + 0.6))
    for i, (tag, r) in enumerate(picks):
        cam, stem = r["camera"], r["stem"]
        rgb = np.array(Image.open(DATA / cam / "test" / "images" / f"{stem}.png").convert("RGB"))
        mask = np.array(Image.open(DATA / cam / "test" / "masks" / f"{stem}.png"))
        mask = three_class(mask[..., 0] if mask.ndim == 3 else mask)
        cy, cx = CENTERS[cam]
        dist = np.hypot(np.arange(64)[:, None] - cy, np.arange(64)[None, :] - cx)
        inside = dist <= 29
        region = binary_erosion(mask == LABEL_CLOUD, iterations=erode_px(SIGMA)) & disk_for(mask, dist)
        old = maps_for(rgb, np.zeros((64, 64), np.float32))["nrbr_cont_fuse"]
        new = two_branch_pos(rgb, cam, profs[cam], K)
        gp, go, gn = gradient(gray(rgb), SIGMA), gradient(old, SIGMA), gradient(new, SIGMA)

        shade = rgb.copy()
        shade[~region] = (shade[~region] * 0.25).astype(np.uint8)
        ax[i, 0].imshow(rgb)
        ax[i, 1].imshow(shade)
        ax[i, 2].imshow(np.where(inside, old, np.nan), cmap="viridis", vmin=0, vmax=1)
        ax[i, 3].imshow(np.where(inside, new, np.nan), cmap="viridis", vmin=0, vmax=1)
        for j, g in ((4, gp), (5, go), (6, gn)):
            mag = np.where(region, np.hypot(*g), np.nan)
            ax[i, j].imshow(mag, cmap="magma", vmin=0, vmax=np.nanmax(mag) or 1.0)
        for j, g in ((5, go), (6, gn)):
            ax[i, j].text(1, 62, f"{scores(gp, g, region)[1]:.2f}", color="white", fontsize=8,
                          bbox=dict(facecolor="black", alpha=0.6, pad=1, linewidth=0))
        ax[i, 0].set_ylabel(f"{tag}\n{cam}\n{stem[-12:]}", fontsize=7)
    for j, c in enumerate(cols):
        ax[0, j].set_title(c, fontsize=8)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"Old vs new thickness map. Maps: yellow = thick, dark = thin / sky. "
                 f"Edges: inside the scored cloud area, sigma = {SIGMA}; number = dir_corr with the photo edges.",
                 fontsize=8)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    path = OUT / "old_vs_new_examples.png"
    path.write_bytes(buf.getvalue())
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
