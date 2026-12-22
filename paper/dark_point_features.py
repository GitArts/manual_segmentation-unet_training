"""What tells a thick dark cloud base from thin dark haze? (exploration, DEV images only)

Images are split in two halves by a hash of their name (split_of). This script
only looks at the DEV half, so a formula designed from it can be tested
honestly on the TEST half.

Dark points: the darker point of each manual A/B pair (both on GT cloud,
brightness differs by >= 0.03). Two groups:
  dark_thick   you called the darker point thicker
  dark_thin    you called the darker point thinner
For each point a few image-only features; AUC = how well a feature alone
separates the two groups (0.5 = not at all, 1 or 0 = perfectly).

  python paper/dark_point_features.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CENTERS, maps_for  # noqa: E402
from edge_agreement import gray  # noqa: E402
from eval_transparency_pairs import on_gt_cloud  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from segment_nrbr import nrbr_map  # noqa: E402
from transparency_pairs import SEG  # noqa: E402

MIN_GAP = 0.03
SKY_FUSE = 0.0  # fuse map value of clear sky (NRBR >= 0.10)


def split_of(camera: str, stem: str) -> str:
    return "dev" if int(hashlib.md5(f"{camera}/{stem}".encode()).hexdigest(), 16) % 2 == 0 else "test"


def load_rgb(camera: str, stem: str) -> np.ndarray:
    return np.array(Image.open(SEG / camera / "test" / "images" / f"{stem}.png").convert("RGB"))


def features(rgb: np.ndarray, camera: str) -> dict[str, np.ndarray]:
    """Per-pixel image-only features."""
    f = rgb.astype(np.float64) / 255.0
    mx, mn = f.max(axis=2), f.min(axis=2)
    cy, cx = CENTERS[camera]
    ys, xs = np.arange(64)[:, None], np.arange(64)[None, :]
    r = np.hypot(ys - cy, xs - cx)
    disk = r <= 29
    I = gray(rgb)
    fuse = maps_for(rgb, np.zeros((64, 64), np.float32))["nrbr_cont_fuse"]
    sky = disk & (fuse <= SKY_FUSE) & (I > 0.02)
    # clear-sky brightness at the same distance from the centre, from this image's own sky pixels
    ref = np.full((64, 64), np.nan)
    if sky.sum() >= 10:
        for rr in range(0, 31):
            ring = disk & (np.abs(r - rr) <= 3)
            s = sky & ring
            if s.sum() >= 3:
                ref[ring & (np.abs(r - rr) <= 0.5)] = np.median(I[s])
        # fill rings without sky from the image-wide sky median
        ref[np.isnan(ref)] = np.median(I[sky])
    return {
        "gray": I,
        "nrbr": nrbr_map(rgb),
        "fuse": fuse,
        "saturation": np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0),
        "radius": r / 29.0,
        "rel_to_sky": I / ref,  # < 1: darker than clear sky at this zenith distance (NaN: no sky in image)
    }


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def collect(split: str):
    pairs = [p for p in json.loads(PAIRS_MANUAL.read_text(encoding="utf-8"))["pairs"]
             if p["answer"] in ("A", "B") and on_gt_cloud(p) and split_of(p["camera"], p["stem"]) == split]
    cache, out = {}, {"dark_thick": [], "dark_thin": [], "bright_thick": [], "bright_thin": []}
    for p in pairs:
        key = (p["camera"], p["stem"])
        if key not in cache:
            cache[key] = features(load_rgb(*key), p["camera"])
        F = cache[key]
        a, b = tuple(p["a"]), tuple(p["b"])
        if abs(F["gray"][a] - F["gray"][b]) < MIN_GAP:
            continue
        dk, br = (a, b) if F["gray"][a] < F["gray"][b] else (b, a)
        thick = a if p["answer"] == "A" else b
        row = lambda pt: {k: float(v[pt]) for k, v in F.items()}  # noqa: E731
        if thick == dk:
            out["dark_thick"].append(row(dk))
            out["bright_thin"].append(row(br))
        else:
            out["dark_thin"].append(row(dk))
            out["bright_thick"].append(row(br))
    return out


def main() -> None:
    g = collect("dev")
    print(f"DEV half: dark_thick {len(g['dark_thick'])}, dark_thin {len(g['dark_thin'])} points")
    keys = list(g["dark_thick"][0])
    print(f"{'feature':12s} {'dark_thick med':>15s} {'dark_thin med':>14s} {'bright_thick med':>17s} {'AUC dark thick vs thin':>24s}")
    for k in keys:
        arr = {n: np.array([r[k] for r in g[n]]) for n in g}
        print(f"{k:12s} {np.nanmedian(arr['dark_thick']):15.3f} {np.nanmedian(arr['dark_thin']):14.3f} "
              f"{np.nanmedian(arr['bright_thick']):17.3f} {auc(arr['dark_thick'], arr['dark_thin']):24.2f}")
    nan = sum(np.isnan(r["rel_to_sky"]) for r in g["dark_thick"] + g["dark_thin"])
    print(f"(rel_to_sky missing for {nan} dark points: no clear sky in those images)")


if __name__ == "__main__":
    main()
