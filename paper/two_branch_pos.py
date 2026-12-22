"""Two-branch map with position-corrected brightness.

Fisheye images change brightness with distance from the centre (lens
vignetting, and the sky itself is brighter/whiter towards the horizon). So a
pixel near the edge can look dark only because of where it is.

Clear-sky profile: for each camera, the median brightness of hand-labelled
clear-sky pixels in the TRAIN split (never the test images) at each distance r
from the image centre (1 px rings). Brightness is then flattened:

    gray_flat = gray * profile(0) / profile(r)      (ratio clipped to [0.5, 2])

and used in the two-branch formula instead of the raw gray:

    t = (c + K * (1 - gray_flat) * min(1, c / C0)) / (1 + K)

K is chosen on the DEV half only (same candidates as two_branch.py), scored
on the TEST half, and also on the old random pairs (pairs.json, labelled
separately, an extra independent check).

  python paper/two_branch_pos.py
"""
from __future__ import annotations

import csv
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CENTERS, CKPT, maps_for  # noqa: E402
from dark_point_features import load_rgb, split_of  # noqa: E402
from edge_agreement import gray  # noqa: E402
from eval_transparency_pairs import on_gt_cloud  # noqa: E402
from fuse_unet_nrbr import geometric_fuse  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from segment_nrbr import LABEL_CLOUD, LABEL_SKY  # noqa: E402
from transparency_pairs import OUT as PAIRS_RANDOM, SEG  # noqa: E402
from two_branch import ALPHA, C0, K_CANDIDATES, evaluate  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "two_branch_pos"
R_MAX = 30


def radius_map(camera: str) -> np.ndarray:
    cy, cx = CENTERS[camera]
    return np.hypot(np.arange(64)[:, None] - cy, np.arange(64)[None, :] - cx)


def clear_sky_profile(camera: str) -> np.ndarray:
    """Median gray of GT clear-sky pixels per 1 px ring, TRAIN split only."""
    r = np.rint(radius_map(camera)).astype(int)
    vals: list[list[float]] = [[] for _ in range(R_MAX + 1)]
    for p in sorted((SEG / camera / "train" / "images").glob("*.png")):
        mask = np.array(Image.open(SEG / camera / "train" / "masks" / p.name))
        mask = mask[..., 0] if mask.ndim == 3 else mask
        sky = mask == LABEL_SKY
        if not sky.any():
            continue
        g = gray(np.array(Image.open(p).convert("RGB")))
        for rr, v in zip(r[sky], g[sky]):
            if rr <= R_MAX:
                vals[rr].append(v)
    prof = np.array([np.median(v) if len(v) >= 50 else np.nan for v in vals])
    # fill empty rings from the nearest filled one
    idx = np.where(~np.isnan(prof))[0]
    return np.interp(np.arange(R_MAX + 1), idx, prof[idx])


def flat_gray(rgb: np.ndarray, camera: str, prof: np.ndarray) -> np.ndarray:
    r = np.clip(radius_map(camera), 0, R_MAX)
    ref = np.interp(r, np.arange(R_MAX + 1), prof)
    ratio = np.clip(prof[0] / ref, 0.5, 2.0)
    return np.clip(gray(rgb) * ratio, 0.0, 1.0)


def two_branch_pos(rgb: np.ndarray, camera: str, prof: np.ndarray, k: float) -> np.ndarray:
    c = maps_for(rgb, np.zeros((64, 64), np.float32))["nrbr_cont_fuse"].astype(np.float64)
    gate = np.minimum(1.0, c / C0)
    return (c + k * (1.0 - flat_gray(rgb, camera, prof)) * gate) / (1.0 + k)


def two_branch_raw(rgb: np.ndarray, k: float) -> np.ndarray:
    c = maps_for(rgb, np.zeros((64, 64), np.float32))["nrbr_cont_fuse"].astype(np.float64)
    return (c + k * (1.0 - gray(rgb)) * np.minimum(1.0, c / C0)) / (1.0 + k)


NAMES = {
    "nrbr_cont_fuse": "NRBR continuous, fuse mapping (old)",
    "two_branch": "NRBR two-branch, raw brightness",
    "two_branch_pos": "NRBR two-branch, position-corrected brightness (new)",
    "seg_nrbr_fuse": "Seg+NRBR, fuse mapping (old)",
    "seg_two_branch": "Seg+NRBR two-branch, raw brightness",
    "seg_two_branch_pos": "Seg+NRBR two-branch, position-corrected brightness (new)",
    "unet": "U-Net P(cloud)",
}


def main() -> None:
    profs = {cam: clear_sky_profile(cam) for cam in CENTERS}
    for cam, p in profs.items():
        print(f"{cam} clear-sky profile (gray at r = 0, 10, 20, 25, 29): "
              + ", ".join(f"{p[i]:.3f}" for i in (0, 10, 20, 25, 29)))

    def load(path: Path) -> list:
        return [p for p in json.loads(path.read_text(encoding="utf-8"))["pairs"]
                if p["answer"] in ("A", "B", "same") and on_gt_cloud(p)]

    manual, random_pairs = load(PAIRS_MANUAL), load(PAIRS_RANDOM)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    probs = {}
    for p in manual + random_pairs:
        key = (p["camera"], p["stem"])
        if key not in probs:
            rgb = load_rgb(*key)
            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                probs[key] = (rgb, F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy())

    def maps_for_k(k_raw: float, k_pos: float) -> dict:
        out = {}
        for key, (rgb, prob) in probs.items():
            m = maps_for(rgb, prob)
            raw = two_branch_raw(rgb, k_raw)
            pos = two_branch_pos(rgb, key[0], profs[key[0]], k_pos)
            out[key] = (gray(rgb), {
                "nrbr_cont_fuse": m["nrbr_cont_fuse"].astype(np.float64),
                "two_branch": raw,
                "two_branch_pos": pos,
                "seg_nrbr_fuse": m["seg_nrbr_fuse"].astype(np.float64),
                "seg_two_branch": geometric_fuse(prob, raw.astype(np.float32), ALPHA).astype(np.float64),
                "seg_two_branch_pos": geometric_fuse(prob, pos.astype(np.float32), ALPHA).astype(np.float64),
                "unet": prob.astype(np.float64),
            })
        return out

    dev = [p for p in manual if split_of(p["camera"], p["stem"]) == "dev"]
    test = [p for p in manual if split_of(p["camera"], p["stem"]) == "test"]
    rng = np.random.default_rng(0)

    print("\nchoosing K for the position-corrected map on DEV only:")
    sweep = {}
    for k in K_CANDIDATES:
        sweep[k] = evaluate(dev, maps_for_k(0.5, k), rng)["two_branch_pos"]["strict"]
        print(f"  K = {k:<5} dev strict {sweep[k]:.1%}")
    k_pos = max(sweep, key=sweep.get)
    print(f"-> K = {k_pos}   (raw-brightness two-branch keeps K = 0.5 from two_branch.py)")

    maps = maps_for_k(0.5, k_pos)
    result = {"C0": C0, "K_raw": 0.5, "K_pos": k_pos, "dev_sweep": sweep,
              "profiles": {c: p.tolist() for c, p in profs.items()}}
    rows = []
    for name, subset in (("test (held-out images)", test), ("dev (used to choose K)", dev),
                         ("all manual pairs", manual), ("random pairs (independent labels)", random_pairs)):
        r = evaluate(subset, maps, rng)
        result[name] = r
        print(f"\n{name} ({len(subset)} pairs)")
        print(f"{'map':20s} {'strict A/B':>20s} {'bright=thick':>13s} {'dark=thick':>11s} {'same bright':>12s}")
        for m, e in r.items():
            print(f"{m:20s} {e['strict']:7.1%} [{e['strict_ci95'][0]:.0%},{e['strict_ci95'][1]:.0%}] n={e['n_ab']:<3d}"
                  f" {e['strict_brighter']:12.1%} {e['strict_darker']:10.1%} {e['strict_same_brightness']:11.1%}")
            k = k_pos if m.endswith("_pos") else (0.5 if "two_branch" in m else "")
            pct = lambda x: "" if x != x else f"{100 * x:.1f}"  # noqa: E731
            rows.append([name, NAMES[m], k, C0 if "two_branch" in m else "",
                         pct(e["strict"]), pct(e["strict_ci95"][0]), pct(e["strict_ci95"][1]), e["n_ab"],
                         pct(e["strict_brighter"]), e["n_brighter"], pct(e["strict_darker"]), e["n_darker"],
                         pct(e["strict_same_brightness"]), e["n_same_brightness"]])
        print(f"(n: bright=thick {r['unet']['n_brighter']}, dark=thick {r['unet']['n_darker']}, "
              f"same brightness {r['unet']['n_same_brightness']})")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "two_branch_pos.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    with (OUT / "two_branch_pos_results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "map", "K", "C0", "strict_agree_pct", "strict_ci95_lo", "strict_ci95_hi", "n_ab_pairs",
                    "brighter_is_thicker_agree_pct", "n_brighter", "darker_is_thicker_agree_pct", "n_darker",
                    "same_brightness_agree_pct", "n_same_brightness"])
        w.writerows(rows)
    figure(probs, profs, k_pos)
    print(OUT)


def figure(probs: dict, profs: dict, k: float) -> None:
    keys = list(probs)[:: max(1, len(probs) // 6)][:6]
    fig, ax = plt.subplots(len(keys) + 1, 4, figsize=(9, 2.3 * (len(keys) + 1)))
    for cam, p in profs.items():
        ax[0, 0].plot(np.arange(len(p)), p, label=cam)
    ax[0, 0].set_title("clear-sky gray vs radius", fontsize=8)
    ax[0, 0].legend(fontsize=7)
    for a in ax[0, 1:]:
        a.axis("off")
    for i, key in enumerate(keys, start=1):
        rgb, _ = probs[key]
        inside = radius_map(key[0]) <= 29
        ax[i, 0].imshow(rgb)
        ax[i, 0].set_ylabel(f"{key[0]}\n{key[1][-12:]}", fontsize=7)
        panels = (("flattened gray", flat_gray(rgb, key[0], profs[key[0]]), "gray"),
                  ("two-branch raw", two_branch_raw(rgb, 0.5), "viridis"),
                  ("two-branch pos", two_branch_pos(rgb, key[0], profs[key[0]], k), "viridis"))
        for j, (title, img, cmap) in enumerate(panels, start=1):
            ax[i, j].imshow(np.where(inside, img, np.nan), cmap=cmap, vmin=0, vmax=1)
            if i == 1:
                ax[i, j].set_title(title, fontsize=9)
        for a in ax[i]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle(f"Position-corrected two-branch map (K = {k}, C0 = {C0}).", fontsize=9)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    (OUT / "two_branch_pos_examples.png").write_bytes(buf.getvalue())
    plt.close(fig)


if __name__ == "__main__":
    main()
