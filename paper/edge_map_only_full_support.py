"""Edge test of the six original maps with an erosion that covers the whole
filter support, so no pixel outside the GT cloud can affect a scored pixel.

  Gaussian: SciPy, cut off at TRUNCATE * sigma -> radius r = int(TRUNCATE * sigma + 0.5)
  Sobel:    3x3 -> 1 more pixel
  Erosion:  r + 1 pixels with a SQUARE (3x3) element, because both kernels are
            square. (edge_agreement.py used 2 + 2*sigma with a cross-shaped
            element, which is smaller than the support when sigma > 0.)

leak_test() replaces everything outside the cloud by noise and measures how
much the gradients at the scored pixels change (0 = no leak).

Output (new file):
  output/paper_metrics/edge_agreement_sync/edge_map_only_full_support.csv

  python paper/edge_map_only_full_support.py            # compare cut-offs 2, 3, 4
  python paper/edge_map_only_full_support.py --save 4   # write the CSV
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter, sobel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CENTERS, CKPT, DATA, disk_for, maps_for  # noqa: E402
from edge_agreement import MIN_PX, SIGMAS, boot, erode_px, gray, scores, three_class  # noqa: E402
from edge_map_only_table import PARAMS  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from summary_tables_best_k import MAPS  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "paper_metrics" / "edge_agreement_sync" / "edge_map_only_full_support.csv"
NAMES = ["gray_photo", *MAPS]
SQUARE = np.ones((3, 3), bool)


def radius(sigma: float, trunc: float) -> int:
    return int(trunc * sigma + 0.5)


def gradient(img, sigma, trunc):
    g = gaussian_filter(img.astype(np.float64), sigma, truncate=trunc) if sigma > 0 else img.astype(np.float64)
    return sobel(g, axis=1), sobel(g, axis=0)


def load() -> list[dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    items = []
    for camera, (cy, cx) in CENTERS.items():
        dist = np.hypot(np.arange(64)[:, None] - cy, np.arange(64)[None, :] - cx)
        for p in sorted((DATA / camera / "test" / "images").glob("*.png")):
            rgb = np.array(Image.open(p).convert("RGB"))
            mask = np.array(Image.open(DATA / camera / "test" / "masks" / p.name))
            mask = three_class(mask[..., 0] if mask.ndim == 3 else mask)
            cloud = mask == LABEL_CLOUD
            if cloud.sum() < MIN_PX:
                continue
            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
            maps = maps_for(rgb, prob)
            maps["gray_photo"] = gray(rgb)
            items.append({"camera": camera, "cloud": cloud, "disk": disk_for(mask, dist), "maps": maps})
    return items


def regions(items, trunc):
    return {s: [binary_erosion(it["cloud"], SQUARE, iterations=radius(s, trunc) + 1) & it["disk"] for it in items]
            for s in SIGMAS}


def leak_test(items, regs, trunc) -> dict:
    rng = np.random.default_rng(1)
    out = {}
    for s in SIGMAS:
        worst = 0.0
        for it, reg in zip(items, regs[s]):
            if reg.sum() < MIN_PX:
                continue
            img = it["maps"]["gray_photo"]
            noisy = np.where(it["cloud"], img, rng.random(img.shape))
            for a, b in zip(gradient(img, s, trunc), gradient(noisy, s, trunc)):
                worst = max(worst, float(np.abs(a - b)[reg].max()))
        out[s] = worst
    return out


def evaluate(items, regs, trunc) -> tuple[dict, dict]:
    """res[name][sigma] = {image index: score}, own images; same = largest-sigma region for all."""
    own = {n: {s: {} for s in SIGMAS} for n in NAMES}
    same = {n: {s: {} for s in SIGMAS} for n in NAMES}
    strict = regs[max(SIGMAS)]
    for i, it in enumerate(items):
        for s in SIGMAS:
            use_own, use_same = regs[s][i].sum() >= MIN_PX, strict[i].sum() >= MIN_PX
            if not (use_own or use_same):
                continue
            grads = {n: gradient(it["maps"][n], s, trunc) for n in NAMES}
            for n in NAMES:
                if use_own:
                    own[n][s][i] = scores(grads["gray_photo"], grads[n], regs[s][i])[1]
                if use_same:
                    same[n][s][i] = scores(grads["gray_photo"], grads[n], strict[i])[1]
    return own, same


def counts(items, idx) -> str:
    c = [items[i]["camera"] for i in idx]
    return f"{len(c)} (SKIPP'D {c.count('Skippd')}, Riga {c.count('Riga')})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", type=float)
    args = ap.parse_args()
    items = load()
    # old rule, for reference: how much leaks in
    old = {s: [binary_erosion(it["cloud"], iterations=erode_px(s)) & it["disk"] for it in items] for s in SIGMAS}
    print("leak, old rule 2+2*sigma, cut-off 4 sigma:", {s: round(v, 4) for s, v in leak_test(items, old, 4.0).items()})
    for trunc in ([args.save] if args.save else [2.0, 3.0, 4.0]):
        regs = regions(items, trunc)
        own, same = evaluate(items, regs, trunc)
        print(f"\ncut-off {trunc:g} sigma, erosion {[radius(s, trunc) + 1 for s in SIGMAS]} px, "
              f"leak {leak_test(items, regs, trunc)}")
        for title, res in (("own images", own), ("same images", same)):
            print(f" {title}: " + "; ".join(f"s{s:g}: {counts(items, res['unet'][s])}" for s in SIGMAS))
            for n in NAMES[1:]:
                print(f"  {MAPS[n][0]:32s} " + "  ".join(f"{np.mean(list(res[n][s].values())):.3f}" for s in SIGMAS))
    if not args.save:
        return

    rng = np.random.default_rng(0)
    head = ["algorithm", "map parameters", "possible value range"]
    with OUT.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        for k, (title, res) in enumerate((
                ("Table 1. Each sigma on all images with enough cloud", own),
                ("Table 2. Every sigma on the same images and the same pixels (region of the largest sigma)", same))):
            if k:
                w.writerow([])
            w.writerow([f"{title}. Direction correlation of the map's edges with the photo's edges inside GT cloud; "
                        f"1 = same edges as the photo. Gaussian cut off at {trunc:g} sigma; GT cloud eroded by "
                        f"Gaussian radius + 1 px (Sobel) with a square element; at least {MIN_PX} px left."])
            cols = []
            for s in SIGMAS:
                r = radius(s, trunc)
                er = radius(max(SIGMAS), trunc) + 1 if res is same else r + 1
                name = "Sobel only" if s == 0 else f"Gaussian sigma {s:g} px ({2*r+1}x{2*r+1}) + Sobel"
                cols += [f"{name}; eroded {er} px; {len(res['unet'][s])} images" + (" - main" if s == 1 else ""), "95% CI"]
            w.writerow(head + cols)
            for n in NAMES:
                label = "Grey photo (ceiling)" if n == "gray_photo" else MAPS[n][0]
                vr = "" if n == "gray_photo" else "0 or 1 (two values)" if n == "nrbr_binary" else "0 to 1"
                cells = []
                for s in SIGMAS:
                    v = np.array(list(res[n][s].values()))
                    lo, hi = boot(v, rng)
                    cells += [f"{v.mean():.3f}", f"{lo:.3f} to {hi:.3f}"]
                w.writerow([label, PARAMS[label], vr, *cells])
    print(OUT)


if __name__ == "__main__":
    main()
