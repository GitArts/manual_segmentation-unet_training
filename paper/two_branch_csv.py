"""Write the two-branch results (two_branch.json from two_branch.py) to a CSV.

Output: output/transparency_pairs/two_branch/two_branch_results.csv
One row per (split, map). Splits: test = held-out images (the honest score),
dev = images used to choose K, all = both.

  python paper/two_branch_csv.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "output" / "transparency_pairs" / "two_branch"
NAMES = {
    "nrbr_cont_fuse": "NRBR continuous, fuse mapping (old)",
    "two_branch": "NRBR two-branch (new)",
    "seg_nrbr_fuse": "Seg+NRBR, fuse mapping (old)",
    "seg_two_branch": "Seg+NRBR two-branch (new)",
    "unet": "U-Net P(cloud)",
}
SPLITS = {"test": "test (held-out images)", "dev": "dev (used to choose K)", "all": "all images"}


def pct(x: float) -> str:
    return "" if x != x else f"{100 * x:.1f}"


def main() -> None:
    data = json.loads((DIR / "two_branch.json").read_text(encoding="utf-8"))
    head = ["split", "map", "K", "C0",
            "strict_agree_pct", "strict_ci95_lo", "strict_ci95_hi", "n_ab_pairs",
            "tol0.1_agree_pct", "tol0.1_ci95_lo", "tol0.1_ci95_hi", "n_pairs",
            "brighter_is_thicker_agree_pct", "n_brighter",
            "darker_is_thicker_agree_pct", "n_darker",
            "same_brightness_agree_pct", "n_same_brightness"]
    rows = []
    for split, split_name in SPLITS.items():
        for key, name in NAMES.items():
            e = data[split][key]
            tb = "two_branch" in key  # K and C0 only apply to the two-branch maps
            rows.append([split_name, name, data["K"] if tb else "", data["C0"] if tb else "",
                         pct(e["strict"]), pct(e["strict_ci95"][0]), pct(e["strict_ci95"][1]), e["n_ab"],
                         pct(e["tol_0.1"]), pct(e["tol_0.1_ci95"][0]), pct(e["tol_0.1_ci95"][1]), e["n"],
                         pct(e["strict_brighter"]), e["n_brighter"],
                         pct(e["strict_darker"]), e["n_darker"],
                         pct(e["strict_same_brightness"]), e["n_same_brightness"]])
    out = DIR / "two_branch_results.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
