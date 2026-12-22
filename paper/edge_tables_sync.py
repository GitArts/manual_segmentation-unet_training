"""Edge agreement (Gaussian + Sobel) as two tables, synced with the pair
tables of summary_tables_best_k.py.

Table 1: the six original maps.
Table 2: the same six maps with two-branch + position correction, each with
the K chosen on all 430 pairs in summary_tables_best_k.py (K_BEST below):

    t = (m + K * (1 - gray_flat) * gate) / (1 + K),  Seg+NRBR: P^0.7 * t^0.3

Edge test as in edge_agreement.py: all test images, GT cloud shrunk by
2 + 2*sigma px, at least MIN_PX pixels left; score = direction correlation
of the map's edges with the photo's edges (1 = same edges as the photo).
The grey photo row is the ceiling (1.0).

Output (new folder): output/paper_metrics/edge_agreement_sync/edge_tables.csv

  python paper/edge_tables_sync.py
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
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from summary_tables_best_k import MAPS, build  # noqa: E402
from two_branch import C0  # noqa: E402
from two_branch_pos import clear_sky_profile, flat_gray  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "paper_metrics" / "edge_agreement_sync" / "edge_tables.csv"
# K chosen on all 430 hand-placed pairs (summary_tables_all_pairs_best_K.csv)
K_BEST = {"nrbr_binary": 0.40, "nrbr_cont_half": 0.10, "nrbr_cont_fuse": 0.55,
          "unet": 0.15, "seg_nrbr_half": 0.15, "seg_nrbr_fuse": 0.80}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    profs = {c: clear_sky_profile(c) for c in CENTERS}
    names = [f"{n}|0" for n in MAPS] + [f"{n}|tb" for n in MAPS] + ["gray_photo"]

    res = {n: {s: [] for s in SIGMAS} for n in names}
    for camera, (cy, cx) in CENTERS.items():
        dist = np.hypot(np.arange(64)[:, None] - cy, np.arange(64)[None, :] - cx)
        for img_path in sorted((DATA / camera / "test" / "images").glob("*.png")):
            rgb = np.array(Image.open(img_path).convert("RGB"))
            mask = np.array(Image.open(DATA / camera / "test" / "masks" / img_path.name))
            mask = three_class(mask[..., 0] if mask.ndim == 3 else mask)
            disk = disk_for(mask, dist)
            regions = {s: binary_erosion(mask == LABEL_CLOUD, iterations=erode_px(s)) & disk for s in SIGMAS}
            regions = {s: r for s, r in regions.items() if r.sum() >= MIN_PX}
            if not regions:
                continue
            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy().astype(np.float64)
            base = {k: v.astype(np.float64) for k, v in maps_for(rgb, prob.astype(np.float32)).items()}
            flat = flat_gray(rgb, camera, profs[camera])
            gate = np.minimum(1.0, base["nrbr_cont_fuse"] / C0)
            photo = gray(rgb)
            maps = {"gray_photo": photo}
            for n, (_, b, seg) in MAPS.items():
                maps[f"{n}|0"] = base[n]
                maps[f"{n}|tb"] = build(base[b], flat, gate, prob, K_BEST[n], seg)
            for s, region in regions.items():
                gp = gradient(photo, s)
                for n in names:
                    res[n][s].append(scores(gp, gradient(maps[n], s), region)[1])

    rng = np.random.default_rng(0)
    n_img = {s: len(res["gray_photo"][s]) for s in SIGMAS}
    head = ["algorithm", "K", "possible value range",
            *(f"sigma {s:g} px ({n_img[s]} images)" + (" - main" if s == 1.0 else "") for s in SIGMAS),
            "sigma 1 px 95% CI"]

    def row(n, label, k, vrange):
        v = {s: np.array(res[n][s]) for s in SIGMAS}
        ci = boot(v[1.0], rng)
        return [label, k, vrange, *(f"{v[s].mean():.3f}" for s in SIGMAS), f"{ci[0]:.3f} to {ci[1]:.3f}"]

    ceiling = row("gray_photo", "Grey photo (ceiling)", "", "")
    t1 = [row(f"{n}|0", lab, "", "0 or 1 (two values)" if n == "nrbr_binary" else "0 to 1")
          for n, (lab, _, _) in MAPS.items()]
    t2 = [row(f"{n}|tb", f"{lab} + two-branch + position correction", f"{K_BEST[n]:.2f}", "0 to 1")
          for n, (lab, _, _) in MAPS.items()]
    note = ("Edge agreement inside GT cloud (Gaussian blur sigma + Sobel; direction correlation with the photo's "
            "edges; 1 = same edges as the photo). All test images with enough cloud; K as in the pair tables.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        for i, (title, rows) in enumerate((("Table 1. Before two-branch and position correction", t1),
                                          ("Table 2. With two-branch and position correction", t2))):
            if i:
                w.writerow([])
            w.writerow([f"{title}. {note}"])
            w.writerow(head)
            w.writerow(ceiling)
            w.writerows(rows)
            print(f"\n{title}")
            for r in [ceiling, *rows]:
                print("  " + " | ".join(r))
    print(OUT)


if __name__ == "__main__":
    main()
