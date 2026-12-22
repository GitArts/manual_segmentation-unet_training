"""Thickness-pair agreement of the original methods only (no two-branch, no
brightness or sun corrections), on the current pair labels.

Methods: NRBR binary, NRBR continuous (1-NRBR)/2, NRBR continuous fuse
mapping, U-Net P(cloud), Seg+NRBR (1-NRBR)/2, Seg+NRBR fuse mapping
(maps_for in brier_test.py). Scoring as in eval_transparency_pairs.py:
  strict      A/B answers only, ties count as half
  tol d       A/B/same answers, map says "same" when |difference| < d
"unsure" and deleted answers are dropped. 95% intervals: bootstrap over pairs.

Each subset is reported for both cameras together and for SKIPP'D and Riga
separately (column "dataset").

Subsets:
  hand-placed, both points on GT cloud   (main)
  hand-placed, all
  script-placed, both points on GT cloud

Output (new file, older result files are not touched):
  output/transparency_pairs/baseline/agreement_baseline.csv

  python paper/agreement_baseline_csv.py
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

from brier_test import CKPT, METHODS, maps_for  # noqa: E402
from dark_point_features import load_rgb  # noqa: E402
from eval_transparency_pairs import on_gt_cloud  # noqa: E402
from flip_experiment import TOLERANCES, score  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from transparency_pairs import OUT as PAIRS_SCRIPT  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "baseline" / "agreement_baseline.csv"
NAMES = {
    "nrbr_binary": "NRBR binary",
    "nrbr_cont_half": "NRBR continuous, (1-NRBR)/2",
    "nrbr_cont_fuse": "NRBR continuous, fuse mapping",
    "unet": "U-Net P(cloud)",
    "seg_nrbr_half": "Seg+NRBR, (1-NRBR)/2",
    "seg_nrbr_fuse": "Seg+NRBR, fuse mapping",
}


def main() -> None:
    def load(path: Path) -> list:
        return [p for p in json.loads(path.read_text(encoding="utf-8"))["pairs"] if p["answer"] in ("A", "B", "same")]

    manual, script = load(PAIRS_MANUAL), load(PAIRS_SCRIPT)
    subsets = {
        "hand-placed, both points on GT cloud (main)": [p for p in manual if on_gt_cloud(p)],
        "hand-placed, all": manual,
        "script-placed, both points on GT cloud": [p for p in script if on_gt_cloud(p)],
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    cache: dict = {}

    def maps(p):
        key = (p["camera"], p["stem"])
        if key not in cache:
            rgb = load_rgb(*key)
            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
            cache[key] = maps_for(rgb, prob)
        return cache[key]

    rng = np.random.default_rng(0)
    head = ["dataset", "subset", "map", "n_pairs", "n_ab_pairs", "n_A", "n_B", "n_same",
            "strict_agree_pct", "strict_ci95_lo", "strict_ci95_hi"]
    for d in TOLERANCES:
        head += [f"tol{d}_agree_pct", f"tol{d}_ci95_lo", f"tol{d}_ci95_hi", f"tol{d}_map_says_same_pct"]
    rows = []
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    for subset, all_pairs in subsets.items():
        for dataset in ("both", "Skippd", "Riga"):
            pairs = [p for p in all_pairs if dataset == "both" or p["camera"] == dataset]
            if not pairs:
                continue
            answers = np.array([p["answer"] for p in pairs])
            counts = [int((answers == a).sum()) for a in ("A", "B", "same")]
            print(f"\n[{dataset}] {subset}: {len(pairs)} pairs (A {counts[0]}, B {counts[1]}, same {counts[2]})")
            for m, label in NAMES.items():
                vals = [(float(maps(p)[m][tuple(p["a"])]), float(maps(p)[m][tuple(p["b"])])) for p in pairs]
                r = score(vals, answers, rng)
                row = [dataset, subset, label, r["n"], r["n_ab"], *counts,
                       pct(r["strict"]), pct(r["strict_ci95"][0]), pct(r["strict_ci95"][1])]
                for d in TOLERANCES:
                    row += [pct(r[f"tol_{d}"]), pct(r[f"tol_{d}_ci95"][0]), pct(r[f"tol_{d}_ci95"][1]),
                            pct(r[f"tol_{d}_says_same"])]
                rows.append(row)
                print(f"  {label:32s} strict {r['strict']:6.1%}   tol 0.05 {r['tol_0.05']:6.1%}   "
                      f"tol 0.1 {r['tol_0.1']:6.1%}   tol 0.2 {r['tol_0.2']:6.1%}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    print(OUT)


if __name__ == "__main__":
    assert set(NAMES) == set(METHODS)
    main()
