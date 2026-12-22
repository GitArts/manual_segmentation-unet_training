"""Dark ("black") cloud pairs: where you called the DARKER point thicker.

Brightness = grayscale of the 64 px photo at the point. A pair counts as a
dark-cloud pair when your thicker point is darker than the other one by at
least --min-gap (0..1 gray units). Manual pairs, both points on GT cloud.

Prints how often each map agrees on these pairs (strict: picks your point),
and draws the darkest agreeing examples for --method (tolerance 0.1, as in
pair_disagreements.py).

  python paper/dark_pairs.py
  python paper/dark_pairs.py --method seg_nrbr_fuse --min-gap 0.05
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

import pair_disagreements as pdis  # noqa: E402
from brier_test import CKPT, METHODS, maps_for  # noqa: E402
from edge_agreement import gray  # noqa: E402
from eval_transparency_pairs import on_gt_cloud  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from transparency_pairs import SEG  # noqa: E402
from unet_model import UNet64  # noqa: E402

N_SHOW = 8


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="nrbr_cont_fuse")
    ap.add_argument("--tol", type=float, default=0.1)
    ap.add_argument("--min-gap", type=float, default=0.03)
    args = ap.parse_args()

    pairs = [p for p in json.loads(PAIRS_MANUAL.read_text(encoding="utf-8"))["pairs"]
             if p["answer"] in ("A", "B") and on_gt_cloud(p)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    cache: dict = {}
    dark, bright, similar = [], [], []
    for p in pairs:
        key = (p["camera"], p["stem"])
        if key not in cache:
            rgb = np.array(Image.open(SEG / p["camera"] / "test" / "images" / f"{p['stem']}.png").convert("RGB"))
            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
            cache[key] = (rgb, maps_for(rgb, prob), gray(rgb))
        rgb, maps, g = cache[key]
        thick, thin = ("a", "b") if p["answer"] == "A" else ("b", "a")
        gap = g[tuple(p[thin])] - g[tuple(p[thick])]  # > 0: your thicker point is darker
        q = {**p, "gap": float(gap), "thick_gray": float(g[tuple(p[thick])]),
             "vals": {m: (float(maps[m][tuple(p["a"])]), float(maps[m][tuple(p["b"])])) for m in METHODS}}
        if gap >= args.min_gap:
            dark.append(q)
        elif gap <= -args.min_gap:
            bright.append(q)
        else:
            similar.append(q)

    print(f"{len(pairs)} A/B pairs on GT cloud: your thicker point is darker in {len(dark)}, "
          f"brighter in {len(bright)} (gap >= {args.min_gap}), rest about equal")
    print(f"{'method':16s} {'dark = thicker':>16s} {'bright = thicker':>18s}   (strict agreement)")
    for m in METHODS:
        def strict(items):
            ok = []
            for q in items:
                va, vb = q["vals"][m]
                want = 1 if q["answer"] == "A" else -1
                ok.append(0.5 if va == vb else float(np.sign(va - vb) == want))
            return np.mean(ok) if ok else float("nan")
        print(f"{m:16s} {strict(dark):16.1%} {strict(bright):18.1%}")

    table(dark, bright, similar)

    agree = []
    for q in dark:
        va, vb = q["vals"][args.method]
        said = "same" if abs(va - vb) < args.tol else ("A" if va > vb else "B")
        if said == q["answer"]:
            agree.append({**q, "va": va, "vb": vb, "said": said})
    print(f"\n{args.method}, tol {args.tol}: agrees on {len(agree)}/{len(dark)} dark-cloud pairs")
    if not agree:
        return
    agree.sort(key=lambda q: q["thick_gray"])  # darkest thicker point first
    show = agree[:N_SHOW]
    pdis.TITLES["agree_dark"] = "AGREE ON DARK CLOUD: you called the darker point thicker, and so does the map"
    fig_cache = {k: (v[0], v[1][args.method]) for k, v in cache.items()}
    pdis.OUT.mkdir(parents=True, exist_ok=True)
    pdis.figure("agree_dark", show, fig_cache, args)
    print(pdis.OUT / f"{args.method}_agree_dark.png")


NAMES = {
    "nrbr_binary": "NRBR binary",
    "nrbr_cont_half": "NRBR continuous, (1-NRBR)/2",
    "nrbr_cont_fuse": "NRBR continuous, fuse mapping",
    "unet": "U-Net P(cloud)",
    "seg_nrbr_half": "Seg+NRBR, (1-NRBR)/2",
    "seg_nrbr_fuse": "Seg+NRBR, fuse mapping",
}


def table(dark: list, bright: list, similar: list) -> None:
    """Per map: share of pairs where it calls the darker point thinner, and its
    agreement / disagreement with the annotator for pairs where the thicker
    point is brighter, darker, or about as bright. Ties count as half, so
    agree + disagree = 100%."""
    import csv

    def agrees(q, m) -> float:
        va, vb = q["vals"][m]
        if va == vb:
            return 0.5
        return float((va > vb) == (q["answer"] == "A"))

    def ad(items, m) -> str:
        a = float(np.mean([agrees(q, m) for q in items]))
        return f"{a:.1%} / {1 - a:.1%}"

    # in `bright` the darker point is the one you called thinner; in `dark` the one you called thicker
    def darker_thinner(m) -> float:
        return float(np.mean([agrees(q, m) for q in bright] + [1 - agrees(q, m) for q in dark]))

    n_d, n_b, n_s = len(dark), len(bright), len(similar)
    n_db, n_all = n_d + n_b, n_d + n_b + n_s
    rows = [["You (annotator)", f"{n_b / n_db:.1%}", "–", "–", "–", "–"]]
    for m, label in NAMES.items():
        overall = float(np.mean([agrees(q, m) for q in dark + bright + similar]))
        rows.append([label, f"{darker_thinner(m):.1%}", ad(bright, m), ad(dark, m), ad(similar, m),
                     f"{overall:.1%} / {1 - overall:.1%}"])
    head = ["Map", f"Calls darker point thinner ({n_db})",
            f"You: brighter is thicker ({n_b}) agree / disagree",
            f"You: darker is thicker ({n_d}) agree / disagree",
            f"Same brightness ({n_s}) agree / disagree",
            f"All pairs ({n_all}) agree / disagree"]
    lines = ["Thickness pairs split by photo brightness at the two points (manual pairs, A/B answers, both "
             "points on GT cloud). Brighter / darker = gray differs by >= 0.03, same brightness = less. "
             "Ties (equal map values) count as half, so agree + disagree = 100%.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    out = ROOT / "output" / "transparency_pairs" / "brightness_table"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
