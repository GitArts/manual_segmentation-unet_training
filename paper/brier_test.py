"""Brier score of each cloud map against the hand masks (full test split).

Brier = mean over pixels of (score - truth)^2, with truth 1 for cloud
(cloud or clouded sun) and 0 for sky or clean sun. Void pixels are skipped.
0 is perfect, 0.25 is always guessing 0.5, 1 is confidently wrong everywhere.

Maps scored:
  nrbr_binary          NRBR < 0.10 as 0/1
  nrbr_cont_half       c = (1 - NRBR) / 2            (SSIM and binary-test scripts)
  nrbr_cont_fuse       c = (0.10 - NRBR) / 0.40      (fuse_unet_nrbr.py)
  unet                 U-Net P(cloud)
  seg_nrbr_half        P^0.7 * c_half^0.3
  seg_nrbr_fuse        P^0.7 * c_fuse^0.3

The disk is radius 29, or 26 when the hand labels stop there (as in
binary_test_metrics.py). The output has pixel-pooled Brier, the per-image mean
with a bootstrap 95% interval, Brier on cloud pixels and on sky pixels, and a
paired Wilcoxon test against the U-Net.

  python paper/brier_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LACISE = ROOT.parent
sys.path.insert(0, str(ROOT))

from fuse_unet_nrbr import geometric_fuse, nrbr_to_cloud_likeness  # noqa: E402
from segment_nrbr import CLOUD_NRBR_MAX, LABEL_CLOUD, LABEL_SUN_CLOUDED, LABEL_VOID, nrbr_map  # noqa: E402
from unet_model import UNet64  # noqa: E402

DATA = LACISE / "Seg_dataset"
CKPT = ROOT / "output" / "checkpoints_seq_riga_ft" / "unet_best.pt"
OUT = ROOT / "output" / "paper_metrics" / "brier_test.json"
ALPHA = 0.7
BATCH = 16
N_BOOT = 2000
CENTERS = {"Skippd": (29.0, 30.0), "Riga": (31.5, 31.5)}
METHODS = ("nrbr_binary", "nrbr_cont_half", "nrbr_cont_fuse", "unet", "seg_nrbr_half", "seg_nrbr_fuse")


def disk_for(mask: np.ndarray, dist: np.ndarray) -> np.ndarray:
    labeled = mask > 0
    radius = 26.0 if labeled.any() and float(dist[labeled].max()) <= 26.0 + 1e-3 else 29.0
    return dist <= radius


def maps_for(rgb: np.ndarray, p_cloud: np.ndarray) -> dict[str, np.ndarray]:
    nrbr = nrbr_map(rgb).astype(np.float32)
    c_half = np.clip((1.0 - nrbr) / 2.0, 0.0, 1.0).astype(np.float32)
    c_fuse = nrbr_to_cloud_likeness(nrbr)
    return {
        "nrbr_binary": (nrbr < CLOUD_NRBR_MAX).astype(np.float32),
        "nrbr_cont_half": c_half,
        "nrbr_cont_fuse": c_fuse,
        "unet": p_cloud,
        "seg_nrbr_half": geometric_fuse(p_cloud, c_half, ALPHA),
        "seg_nrbr_fuse": geometric_fuse(p_cloud, c_fuse, ALPHA),
    }


def boot_ci(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float | None:
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    if np.allclose(a, b):
        return 1.0
    return float(wilcoxon(a, b).pvalue)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    rng = np.random.default_rng(0)

    summary: dict = {"checkpoint": CKPT.name, "alpha": ALPHA, "cameras": {}}
    all_per_image = {m: [] for m in METHODS}
    all_sums = {m: {"se": 0.0, "n": 0, "se_cloud": 0.0, "n_cloud": 0, "se_sky": 0.0, "n_sky": 0} for m in METHODS}

    for camera, (cy, cx) in CENTERS.items():
        ys = np.arange(64)[:, None]
        xs = np.arange(64)[None, :]
        dist = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
        stems = sorted(p.stem for p in (DATA / camera / "test" / "images").glob("*.png"))
        images, masks = [], []
        for stem in stems:
            images.append(np.array(Image.open(DATA / camera / "test" / "images" / f"{stem}.png").convert("RGB")))
            mask = np.array(Image.open(DATA / camera / "test" / "masks" / f"{stem}.png"))
            masks.append(mask[..., 0] if mask.ndim == 3 else mask)
        probs = []
        with torch.no_grad():
            for start in range(0, len(images), BATCH):
                batch = np.stack([im.transpose(2, 0, 1) for im in images[start : start + BATCH]]).astype(np.float32) / 255.0
                logit = model(torch.from_numpy(np.ascontiguousarray(batch)).to(device))
                probs.append(F.softmax(logit, dim=1)[:, LABEL_CLOUD].cpu().numpy())
        prob = np.concatenate(probs, axis=0)

        per_image = {m: [] for m in METHODS}
        sums = {m: {"se": 0.0, "n": 0, "se_cloud": 0.0, "n_cloud": 0, "se_sky": 0.0, "n_sky": 0} for m in METHODS}
        for index in range(len(stems)):
            mask = masks[index]
            valid = disk_for(mask, dist) & (mask != LABEL_VOID)
            truth = ((mask == LABEL_CLOUD) | (mask == LABEL_SUN_CLOUDED)).astype(np.float32)
            for name, score in maps_for(images[index], prob[index]).items():
                err = (score - truth) ** 2
                cloud = valid & (truth == 1)
                sky = valid & (truth == 0)
                per_image[name].append(float(err[valid].mean()))
                for acc in (sums[name], all_sums[name]):
                    acc["se"] += float(err[valid].sum())
                    acc["n"] += int(valid.sum())
                    acc["se_cloud"] += float(err[cloud].sum())
                    acc["n_cloud"] += int(cloud.sum())
                    acc["se_sky"] += float(err[sky].sum())
                    acc["n_sky"] += int(sky.sum())
        cam_out = {"n_images": len(stems)}
        for name in METHODS:
            vals = np.asarray(per_image[name])
            all_per_image[name].extend(per_image[name])
            s = sums[name]
            cam_out[name] = {
                "brier_pixels": s["se"] / s["n"],
                "brier_image_mean": float(vals.mean()),
                "ci95": boot_ci(vals, rng),
                "brier_on_cloud": s["se_cloud"] / max(s["n_cloud"], 1),
                "brier_on_sky": s["se_sky"] / max(s["n_sky"], 1),
            }
        summary["cameras"][camera] = cam_out

    total = {"n_images": len(all_per_image["unet"])}
    ref = np.asarray(all_per_image["unet"])
    for name in METHODS:
        vals = np.asarray(all_per_image[name])
        s = all_sums[name]
        total[name] = {
            "brier_pixels": s["se"] / s["n"],
            "brier_image_mean": float(vals.mean()),
            "ci95": boot_ci(vals, rng),
            "brier_on_cloud": s["se_cloud"] / max(s["n_cloud"], 1),
            "brier_on_sky": s["se_sky"] / max(s["n_sky"], 1),
            "wilcoxon_p_vs_unet": None if name == "unet" else wilcoxon_p(vals, ref),
            "images_better_than_unet": None if name == "unet" else int((vals < ref).sum()),
        }
    summary["total"] = total

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    header = f"{'method':16s} {'pixels':>8s} {'img mean':>9s} {'95% CI':>17s} {'cloud px':>9s} {'sky px':>8s}"
    for label, block in [*summary["cameras"].items(), ("TOTAL", total)]:
        print(f"\n{label}  (n = {block['n_images']})\n{header}")
        for name in METHODS:
            r = block[name]
            extra = ""
            if label == "TOTAL" and name != "unet":
                p = r["wilcoxon_p_vs_unet"]
                extra = f"   better than U-Net on {r['images_better_than_unet']}/{block['n_images']}" + (f", p={p:.2g}" if p is not None else "")
            print(f"{name:16s} {r['brier_pixels']:8.4f} {r['brier_image_mean']:9.4f} "
                  f"[{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] {r['brier_on_cloud']:9.4f} {r['brier_on_sky']:8.4f}{extra}")
    print(f"\n{OUT}")


if __name__ == "__main__":
    main()
