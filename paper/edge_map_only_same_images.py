"""edge_map_only.csv again, but every sigma is scored on the SAME images and the
SAME pixels, so the columns differ only in the blur.

The region is the strictest one, that of sigma 2: GT cloud shrunk by
erode_px(2) = 6 px, at least MIN_PX pixels left. The sigma 2 column must
therefore equal the one in edge_map_only.csv.

Output (new file):
  output/paper_metrics/edge_agreement_sync/edge_map_only_same_images.csv

  python paper/edge_map_only_same_images.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CENTERS, CKPT, DATA, disk_for, maps_for  # noqa: E402
from edge_agreement import MIN_PX, SIGMAS, boot, erode_px, gradient, gray, scores, three_class  # noqa: E402
from edge_map_only_table import PARAMS  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from summary_tables_best_k import MAPS  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "paper_metrics" / "edge_agreement_sync" / "edge_map_only_same_images.csv"
MARGIN = erode_px(max(SIGMAS))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    names = ["gray_photo", *MAPS]
    res = {n: {s: [] for s in SIGMAS} for n in names}
    count = {}
    for camera, (cy, cx) in CENTERS.items():
        dist = np.hypot(np.arange(64)[:, None] - cy, np.arange(64)[None, :] - cx)
        count[camera] = 0
        for img_path in sorted((DATA / camera / "test" / "images").glob("*.png")):
            rgb = np.array(Image.open(img_path).convert("RGB"))
            mask = np.array(Image.open(DATA / camera / "test" / "masks" / img_path.name))
            mask = three_class(mask[..., 0] if mask.ndim == 3 else mask)
            region = binary_erosion(mask == LABEL_CLOUD, iterations=MARGIN) & disk_for(mask, dist)
            if region.sum() < MIN_PX:
                continue
            count[camera] += 1
            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
            maps = maps_for(rgb, prob)
            photo = gray(rgb)
            maps["gray_photo"] = photo
            for s in SIGMAS:
                gp = gradient(photo, s)
                for n in names:
                    res[n][s].append(scores(gp, gradient(maps[n], s), region)[1])

    n_img = sum(count.values())
    print(count, n_img, "margin", MARGIN)
    rng = np.random.default_rng(0)
    with OUT.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow([f"Structure (edge) agreement of the original maps inside GT cloud. Direction correlation of the "
                    f"map's edges with the photo's edges; 1 = same edges as the photo. All columns use the same "
                    f"{n_img} images and the same pixels (GT cloud shrunk by {MARGIN} px)."])
        w.writerow(["algorithm", "map parameters", "possible value range",
                    *("Sobel only (no blur)" if s == 0 else
                      f"Gaussian + Sobel, sigma {s:g} px" + (" - main" if s == 1.0 else "") for s in SIGMAS),
                    "sigma 1 px 95% CI"])
        for n in names:
            label = "Grey photo (ceiling)" if n == "gray_photo" else MAPS[n][0]
            vrange = "" if n == "gray_photo" else "0 or 1 (two values)" if n == "nrbr_binary" else "0 to 1"
            vals = [f"{np.mean(res[n][s]):.3f}" for s in SIGMAS]
            ci = boot(np.array(res[n][1.0]), rng)
            w.writerow([label, PARAMS[label], vrange, *vals, f"{ci[0]:.3f} to {ci[1]:.3f}"])
            zero = sum(v == 0 for v in res[n][1.0])
            print(" | ".join([label, *vals, f"{ci[0]:.3f}-{ci[1]:.3f}", f"zero-score images {zero}"]))
    print(OUT)


if __name__ == "__main__":
    main()
