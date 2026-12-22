"""Why does NRBR binary's edge score rise with sigma?

Claim: its edges inside the scored area come only from its own 0/1 steps
(thin cloud parts with NRBR > 0.10 inside the hand-labelled cloud). Check:
split images by whether the binary map is all 1 over every pixel that feeds the
scored area's gradient (scored area grown by ceil(2*sigma) + 1 px for the blur
and Sobel). "flat" images should score ~0; the rise should come from "steps".

  python paper/binary_edge_check.py
"""
from __future__ import annotations

import json
import math
import sys
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CENTERS, DATA, disk_for, maps_for  # noqa: E402
from edge_agreement import MIN_PX, OUT, SIGMAS, erode_px, gradient, gray, scores, three_class  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402

EX_SIGMA = 1.0
N_EX = 3


def main() -> None:
    rows = []
    for camera, (cy, cx) in CENTERS.items():
        ys, xs = np.arange(64)[:, None], np.arange(64)[None, :]
        dist = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
        for img_path in sorted((DATA / camera / "test" / "images").glob("*.png")):
            stem = img_path.stem
            rgb = np.array(Image.open(img_path).convert("RGB"))
            mask = np.array(Image.open(DATA / camera / "test" / "masks" / f"{stem}.png"))
            mask = three_class(mask[..., 0] if mask.ndim == 3 else mask)
            disk = disk_for(mask, dist)
            binary = maps_for(rgb, np.zeros((64, 64), np.float32))["nrbr_binary"]
            photo = gray(rgb)
            row = {"camera": camera, "stem": stem, "by_sigma": {}}
            for s in SIGMAS:
                region = binary_erosion(mask == LABEL_CLOUD, iterations=erode_px(s)) & disk
                if region.sum() < MIN_PX:
                    continue
                feed = binary_dilation(region, iterations=math.ceil(2 * s) + 1)
                flat = bool(binary[feed].min() == 1.0)
                _, d = scores(gradient(photo, s), gradient(binary, s), region)
                row["by_sigma"][str(s)] = {
                    "flat": flat, "dir": d,
                    "sky_frac_in_region": float(1.0 - binary[region].mean()),
                }
            if row["by_sigma"]:
                rows.append(row)

    summary = {}
    print(f"{'sigma':>5s} {'group':>6s} {'n':>4s} {'dir_corr':>9s} {'sky px in area':>15s}")
    for s in SIGMAS:
        sk = str(s)
        summary[sk] = {}
        for grp, want in (("flat", True), ("steps", False)):
            v = [r["by_sigma"][sk] for r in rows if sk in r["by_sigma"] and r["by_sigma"][sk]["flat"] == want]
            d = np.array([x["dir"] for x in v]) if v else np.array([np.nan])
            sf = np.array([x["sky_frac_in_region"] for x in v]) if v else np.array([np.nan])
            summary[sk][grp] = {"n": len(v), "dir_mean": float(np.nanmean(d)), "dir_max": float(np.nanmax(d)),
                                "sky_frac_mean": float(np.nanmean(sf))}
            print(f"{s:5.1f} {grp:>6s} {len(v):4d} {np.nanmean(d):9.3f} {100 * np.nanmean(sf):14.1f}%")

    # same images at every sigma, only those with steps: does the score still rise?
    both = [r for r in rows if all(str(s) in r["by_sigma"] and not r["by_sigma"][str(s)]["flat"] for s in SIGMAS)]
    trend = {str(s): float(np.mean([r["by_sigma"][str(s)]["dir"] for r in both])) for s in SIGMAS}
    print(f"\nsame {len(both)} images with steps at all scales: " + "  ".join(f"σ={k}: {v:.3f}" for k, v in trend.items()))
    summary["steps_same_images"] = {"n": len(both), "dir_mean": trend}
    (OUT / "binary_edge_check.json").write_text(json.dumps({"summary": summary, "per_image": rows}, indent=1), encoding="utf-8")

    figure(rows)


def figure(rows: list[dict]) -> None:
    sk = str(EX_SIGMA)
    have = [r for r in rows if sk in r["by_sigma"]]
    flat = [r for r in have if r["by_sigma"][sk]["flat"]][:N_EX]
    steps = sorted([r for r in have if not r["by_sigma"][sk]["flat"]],
                   key=lambda r: r["by_sigma"][sk]["sky_frac_in_region"])
    pick = steps[len(steps) // 2: len(steps) // 2 + N_EX]  # typical, not extreme
    items = [("flat", r) for r in flat] + [("steps", r) for r in pick]
    cols = ["photo", "scored area", "NRBR binary", "binary edges", "photo edges"]
    fig, ax = plt.subplots(len(items), len(cols), figsize=(2.0 * len(cols), 2.1 * len(items)))
    for i, (grp, r) in enumerate(items):
        camera, stem = r["camera"], r["stem"]
        rgb = np.array(Image.open(DATA / camera / "test" / "images" / f"{stem}.png").convert("RGB"))
        mask = np.array(Image.open(DATA / camera / "test" / "masks" / f"{stem}.png"))
        mask = three_class(mask[..., 0] if mask.ndim == 3 else mask)
        cy, cx = CENTERS[camera]
        ys, xs = np.arange(64)[:, None], np.arange(64)[None, :]
        region = binary_erosion(mask == LABEL_CLOUD, iterations=erode_px(EX_SIGMA)) & disk_for(
            mask, np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2))
        binary = maps_for(rgb, np.zeros((64, 64), np.float32))["nrbr_binary"]
        gb = np.hypot(*gradient(binary, EX_SIGMA))
        gp = np.hypot(*gradient(gray(rgb), EX_SIGMA))
        shade = rgb.copy()
        shade[~region] = (shade[~region] * 0.25).astype(np.uint8)
        ax[i, 0].imshow(rgb)
        ax[i, 1].imshow(shade)
        ax[i, 2].imshow(binary, cmap="gray", vmin=0, vmax=1)
        ax[i, 2].contour(region, levels=[0.5], colors="red", linewidths=0.8)
        ax[i, 3].imshow(np.where(region, gb, np.nan), cmap="magma", vmin=0, vmax=max(gb[region].max(), 1e-6))
        ax[i, 4].imshow(np.where(region, gp, np.nan), cmap="magma", vmin=0, vmax=gp[region].max())
        info = r["by_sigma"][sk]
        ax[i, 0].set_ylabel(f"{grp.upper()}\n{camera} {stem[-6:]}", fontsize=8)
        ax[i, 3].set_xlabel(f"dir_corr {info['dir']:.2f}", fontsize=8)
        ax[i, 2].set_xlabel(f"sky px in area {100 * info['sky_frac_in_region']:.0f}%", fontsize=8)
        for j, c in enumerate(cols):
            if i == 0:
                ax[i, j].set_title(c, fontsize=9)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"NRBR binary inside the scored area (σ = {EX_SIGMA}). FLAT: all cloud, no edges. "
                 "STEPS: thin parts flip to sky.\nRed line = scored area. Binary white = cloud.", fontsize=9)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    path = OUT / "binary_edge_check.png"
    path.write_bytes(buf.getvalue())
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
