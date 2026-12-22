"""Edge agreement (same test as edge_agreement.py) for the new thickness maps.

Same images, scored area (GT cloud shrunk by 2 + 2*sigma px), MIN_PX and
dir_corr as edge_agreement.py. Old maps are recomputed here as a reference
so the rows are directly comparable; old result files are not touched.

Output: output/paper_metrics/edge_agreement_new/edge_agreement_new.json and .csv

  python paper/edge_agreement_new.py
"""
from __future__ import annotations

import csv
import json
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

from brier_test import CENTERS, CKPT, DATA, disk_for, maps_for, wilcoxon_p  # noqa: E402
from edge_agreement import MIN_PX, SIGMAS, boot, erode_px, gradient, gray, scores, three_class  # noqa: E402
from fuse_unet_nrbr import geometric_fuse  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from two_branch import ALPHA  # noqa: E402
from two_branch_pos import clear_sky_profile, two_branch_pos  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "paper_metrics" / "edge_agreement_new"
K = 0.5
NAMES = {
    "nrbr_cont_fuse": "NRBR continuous, fuse mapping (old)",
    "two_branch_pos": "NRBR two-branch, position-corrected (new)",
    "unet": "U-Net P(cloud)",
    "seg_nrbr_fuse": "Seg+NRBR, fuse mapping (old)",
    "seg_two_branch_pos": "Seg+NRBR two-branch, position-corrected (new)",
}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    profs = {c: clear_sky_profile(c) for c in CENTERS}
    rng = np.random.default_rng(0)

    rows = []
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
                prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
            m = maps_for(rgb, prob)
            t = two_branch_pos(rgb, camera, profs[camera], K)
            maps = {
                "nrbr_cont_fuse": m["nrbr_cont_fuse"], "two_branch_pos": t, "unet": prob,
                "seg_nrbr_fuse": m["seg_nrbr_fuse"],
                "seg_two_branch_pos": geometric_fuse(prob, t.astype(np.float32), ALPHA),
            }
            photo = gray(rgb)
            row = {"camera": camera, "stem": img_path.stem}
            for name in NAMES:
                row[name] = {}
            for s, region in regions.items():
                gp = gradient(photo, s)
                for name in NAMES:
                    row[name][str(s)] = scores(gp, gradient(maps[name], s), region)
            rows.append(row)

    summary, csv_rows = {}, []
    for s in SIGMAS:
        sk = str(s)
        rs = [r for r in rows if sk in r["unet"]]
        ref = np.array([r["unet"][sk][1] for r in rs])
        summary[sk] = {"n_images": len(rs)}
        print(f"\nsigma = {sk} px ({len(rs)} images)   dir_corr")
        for name, label in NAMES.items():
            d = np.array([r[name][sk][1] for r in rs])
            ci = boot(d, rng)
            e = {"dir_corr": float(d.mean()), "dir_ci95": ci}
            if name != "unet":
                e["better_than_unet"] = int((d > ref).sum())
                e["wilcoxon_p_vs_unet"] = wilcoxon_p(d, ref)
            summary[sk][name] = e
            extra = f"  better than U-Net {e['better_than_unet']}/{len(rs)}" if name != "unet" else ""
            print(f"  {label:48s} {d.mean():.3f} [{ci[0]:.3f}, {ci[1]:.3f}]{extra}")
            csv_rows.append([sk, label, f"{d.mean():.4f}", f"{ci[0]:.4f}", f"{ci[1]:.4f}",
                             e.get("better_than_unet", ""), len(rs), e.get("wilcoxon_p_vs_unet", "")])
        # new vs old directly
        for new, old in (("two_branch_pos", "nrbr_cont_fuse"), ("seg_two_branch_pos", "seg_nrbr_fuse")):
            a = np.array([r[new][sk][1] for r in rs])
            b = np.array([r[old][sk][1] for r in rs])
            summary[sk][f"{new}_vs_{old}"] = {"mean_diff": float((a - b).mean()), "new_better": int((a > b).sum()),
                                              "wilcoxon_p": wilcoxon_p(a, b)}
            print(f"  {new} - {old}: {(a - b).mean():+.3f}  (new higher on {(a > b).sum()}/{len(rs)}, "
                  f"p = {wilcoxon_p(a, b):.2g})")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "edge_agreement_new.json").write_text(json.dumps({"K": K, "summary": summary, "per_image": rows}, indent=1),
                                                 encoding="utf-8")
    with (OUT / "edge_agreement_new.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sigma_px", "map", "dir_corr", "dir_ci95_lo", "dir_ci95_hi", "better_than_unet", "n_images",
                    "wilcoxon_p_vs_unet"])
        w.writerows(csv_rows)
    print(OUT)


if __name__ == "__main__":
    main()
