"""ALL-DATA version of summary_tables.py: no dev/test split. d is chosen on
all 430 hand-placed pairs and the tables are computed on the same 430 pairs.
(K = 0.5 for two-branch is kept as before.)

Two compact summary tables in one CSV: before / after the two-branch and
position-correction formulas.

Pairs: hand-placed, both points on GT cloud, TEST half (held-out images),
both cameras. Each map answers A / B / "same" using its own tolerance d,
the d chosen on the DEV half (three_class_all.py). Every answer scores 1
(matches the annotator) or 0. No half points.

Columns
  value range           min .. max of the map over the sky disk of the
                        test-half images (observed)
  d                     dev-chosen tolerance
  agree without "same"  pairs you answered A or B
  agree with "same"     all pairs
  you: darker thicker   pairs where you picked the darker point as thicker
  you: brighter thicker pairs where you picked the brighter point
  map: darker thinner   share of pairs (you A/B, brightness differs) where the
                        map gives the darker point the lower value
  map: brighter thinner same, brighter point lower; the rest = map "same"
Brighter / darker: photo gray at the point differs by >= 0.03.

Output (new file): output/transparency_pairs/summary/summary_tables.csv

  python paper/summary_tables.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CENTERS, CKPT, maps_for  # noqa: E402
from dark_point_features import load_rgb, split_of  # noqa: E402
from edge_agreement import gray  # noqa: E402
from eval_transparency_pairs import on_gt_cloud  # noqa: E402
from fuse_unet_nrbr import geometric_fuse  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from three_class_all import GRID, K, said  # noqa: E402
from two_branch import ALPHA, MIN_GAP  # noqa: E402
from two_branch_pos import clear_sky_profile, radius_map, two_branch_pos, two_branch_raw  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "summary" / "summary_tables_all_pairs.csv"
BEFORE = {
    "nrbr_binary": "NRBR binary",
    "nrbr_cont_half": "NRBR continuous, (1-NRBR)/2",
    "nrbr_cont_fuse": "NRBR continuous, fuse mapping",
    "unet": "U-Net P(cloud)",
    "seg_nrbr_half": "Seg+NRBR, (1-NRBR)/2",
    "seg_nrbr_fuse": "Seg+NRBR, fuse mapping",
}
AFTER = {
    "two_branch": "NRBR two-branch",
    "two_branch_pos": "NRBR two-branch + position correction",
    "seg_two_branch": "Seg+NRBR two-branch",
    "seg_two_branch_pos": "Seg+NRBR two-branch + position correction",
}


def main() -> None:
    profs = {c: clear_sky_profile(c) for c in CENTERS}
    pairs = [p for p in json.loads(PAIRS_MANUAL.read_text(encoding="utf-8"))["pairs"]
             if p["answer"] in ("A", "B", "same") and on_gt_cloud(p)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    maps = {}
    for p in pairs:
        key = (p["camera"], p["stem"])
        if key in maps:
            continue
        rgb = load_rgb(*key)
        x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
        with torch.no_grad():
            prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
        m = {k: v.astype(np.float64) for k, v in maps_for(rgb, prob).items()}
        m["two_branch"] = two_branch_raw(rgb, K)
        m["two_branch_pos"] = two_branch_pos(rgb, key[0], profs[key[0]], K)
        for k in ("two_branch", "two_branch_pos"):
            m[f"seg_{k}"] = geometric_fuse(prob, m[k].astype(np.float32), ALPHA).astype(np.float64)
        maps[key] = (gray(rgb), m)

    dev = test = pairs  # no split: choose d and score on all pairs

    def diffs(sub, name):
        return np.array([maps[(p["camera"], p["stem"])][1][name][tuple(p["a"])]
                         - maps[(p["camera"], p["stem"])][1][name][tuple(p["b"])] for p in sub])

    ans = np.array([p["answer"] for p in test])
    ab = ans != "same"
    # brightness of each pair: +1 = A brighter, -1 = A darker, 0 = similar
    g = np.array([maps[(p["camera"], p["stem"])][0][tuple(p["a"])]
                  - maps[(p["camera"], p["stem"])][0][tuple(p["b"])] for p in test])
    bright = np.where(g >= MIN_GAP, 1, np.where(g <= -MIN_GAP, -1, 0))
    darker_thicker = ab & (bright != 0) & (((ans == "A") & (bright == -1)) | ((ans == "B") & (bright == 1)))
    brighter_thicker = ab & (bright != 0) & ~darker_thicker
    differ = ab & (bright != 0)
    test_keys = {(p["camera"], p["stem"]) for p in test}

    head = ["algorithm", "value range on these images (min to max)", "d (best on all pairs)",
            f"agreement without 'same' ({ab.sum()} A/B pairs) %",
            f"agreement with 'same' ({len(test)} pairs) %",
            f"you: darker point thicker ({darker_thicker.sum()} pairs) agreement %",
            f"you: brighter point thicker ({brighter_thicker.sum()} pairs) agreement %",
            f"calls darker point thinner ({differ.sum()} pairs) %",
            f"calls brighter point thinner ({differ.sum()} pairs) %"]
    you = ["You (annotator)", "", "", "", "", "", "",
           f"{100 * brighter_thicker.sum() / differ.sum():.1f}", f"{100 * darker_thicker.sum() / differ.sum():.1f}"]

    def row(name, label):
        dd = diffs(dev, name)
        dev_ans = np.array([p["answer"] for p in dev])
        d = float(GRID[int(np.argmax([(said(dd, x) == dev_ans).mean() for x in GRID]))])
        s = said(diffs(test, name), d)
        ok = s == ans
        # map's own pick, as darker/brighter
        a_lower = s == "B"  # map: A thinner
        b_lower = s == "A"
        darker_lower = ((bright == -1) & a_lower) | ((bright == 1) & b_lower)
        brighter_lower = ((bright == 1) & a_lower) | ((bright == -1) & b_lower)
        vals = np.concatenate([maps[k][1][name][radius_map(k[0]) <= 29] for k in sorted(test_keys)])
        pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
        return [label, f"{vals.min():.3f} to {vals.max():.3f}", f"{d:.3f}", pct(ok[ab].mean()), pct(ok.mean()),
                pct(ok[darker_thicker].mean()), pct(ok[brighter_thicker].mean()),
                pct(darker_lower[differ].mean()), pct(brighter_lower[differ].mean())]

    tables = [("Table 1. Before two-branch and position correction", BEFORE),
              ("Table 2. With two-branch and position correction", AFTER)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        for i, (title, names) in enumerate(tables):
            if i:
                w.writerow([])
            w.writerow([f"{title}. All hand-placed pairs (both points on GT cloud), both cameras, {len(test)} pairs, d chosen on the same pairs "
                        f"(A {(ans == 'A').sum()}, B {(ans == 'B').sum()}, same {(ans == 'same').sum()}). "
                        f"Scores 1 or 0, no half points."])
            w.writerow(head)
            w.writerow(you)
            print(f"\n{title}")
            for name, label in names.items():
                r = row(name, label)
                w.writerow(r)
                print("  " + " | ".join(r))
    print("\n" + " | ".join(head))
    print(OUT)


if __name__ == "__main__":
    main()
