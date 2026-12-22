"""Pair agreement INCLUDING the annotator's "same" answers.

A map says "same" when its two values differ by less than a tolerance d,
otherwise it says A or B. Equal values (a tie) always count as "same". A pair agrees when that matches the annotator
(A / B / same). Every pair counts, so n = all pairs with an answer.

Because maps use different value ranges, each map gets its own d:
chosen on the DEV half (grid 0.00 .. 0.30, step 0.005) and reported on the
TEST half. Fixed d = 0.05 / 0.10 / 0.20 are reported too.

Output (new folder, old results untouched):
  output/transparency_pairs/with_same/with_same_results.csv and .json

  python paper/with_same.py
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
from edge_agreement import boot  # noqa: E402
from eval_transparency_pairs import on_gt_cloud  # noqa: E402
from fuse_unet_nrbr import geometric_fuse  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from transparency_pairs import OUT as PAIRS_SCRIPT  # noqa: E402
from two_branch import ALPHA  # noqa: E402
from two_branch_pos import clear_sky_profile, two_branch_pos  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "with_same"
K = 0.5
GRID = np.round(np.arange(0.0, 0.3001, 0.005), 3)
FIXED = (0.05, 0.10, 0.20)
NAMES = {
    "nrbr_binary": "NRBR binary",
    "nrbr_cont_half": "NRBR continuous, (1-NRBR)/2",
    "nrbr_cont_fuse": "NRBR continuous, fuse mapping",
    "unet": "U-Net P(cloud)",
    "seg_nrbr_half": "Seg+NRBR, (1-NRBR)/2",
    "seg_nrbr_fuse": "Seg+NRBR, fuse mapping",
    "two_branch_pos": "NRBR two-branch, position-corrected (new)",
    "seg_two_branch_pos": "Seg+NRBR two-branch, position-corrected (new)",
}


def agree(diff: np.ndarray, answers: np.ndarray, d: float) -> np.ndarray:
    said = np.where((np.abs(diff) < d) | (diff == 0), "same", np.where(diff > 0, "A", "B"))
    return (said == answers).astype(float)


def main() -> None:
    profs = {c: clear_sky_profile(c) for c in CENTERS}

    def load(path: Path) -> list:
        return [p for p in json.loads(path.read_text(encoding="utf-8"))["pairs"]
                if p["answer"] in ("A", "B", "same") and on_gt_cloud(p)]

    manual, script = load(PAIRS_MANUAL), load(PAIRS_SCRIPT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    maps = {}
    for p in manual + script:
        key = (p["camera"], p["stem"])
        if key in maps:
            continue
        rgb = load_rgb(*key)
        x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
        with torch.no_grad():
            prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
        m = {k: v.astype(np.float64) for k, v in maps_for(rgb, prob).items()}
        tb = two_branch_pos(rgb, key[0], profs[key[0]], K)
        m["two_branch_pos"] = tb
        m["seg_two_branch_pos"] = geometric_fuse(prob, tb.astype(np.float32), ALPHA).astype(np.float64)
        maps[key] = m

    def diffs(pairs, name):
        return np.array([maps[(p["camera"], p["stem"])][name][tuple(p["a"])]
                         - maps[(p["camera"], p["stem"])][name][tuple(p["b"])] for p in pairs])

    dev = [p for p in manual if split_of(p["camera"], p["stem"]) == "dev"]
    test = [p for p in manual if split_of(p["camera"], p["stem"]) == "test"]
    dev_ans = np.array([p["answer"] for p in dev])
    chosen = {}
    for name in NAMES:
        dd = diffs(dev, name)
        scores = [agree(dd, dev_ans, d).mean() for d in GRID]
        chosen[name] = float(GRID[int(np.argmax(scores))])

    rng = np.random.default_rng(0)
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    rows, result = [], {"dev_chosen_tolerance": chosen}
    subsets = {"test half (held-out images)": test, "all hand-placed pairs": manual, "script-placed pairs": script}
    for sname, subset in subsets.items():
        for ds in ("both", "Skippd", "Riga"):
            sub = [p for p in subset if ds == "both" or p["camera"] == ds]
            ans = np.array([p["answer"] for p in sub])
            n = [len(sub)] + [int((ans == a).sum()) for a in ("A", "B", "same")]
            print(f"\n[{ds}] {sname}: {n[0]} pairs (A {n[1]}, B {n[2]}, same {n[3]})")
            print(f"  {'map':48s} {'dev-chosen d':>12s} {'agree':>7s} {'95% CI':>13s}   d=0.05  d=0.10  d=0.20")
            for name, label in NAMES.items():
                dd = diffs(sub, name)
                ok = agree(dd, ans, chosen[name])
                ci = boot(ok, rng)
                fixed = [agree(dd, ans, d).mean() for d in FIXED]
                said_same = float(((np.abs(dd) < chosen[name]) | (dd == 0)).mean())
                result[f"{sname} | {ds} | {name}"] = {"d": chosen[name], "agree": float(ok.mean()), "ci95": ci,
                                                      "fixed": dict(zip(map(str, FIXED), fixed))}
                print(f"  {label:48s} {chosen[name]:12.3f} {ok.mean():7.1%} [{ci[0]:.0%}, {ci[1]:.0%}]  "
                      + "  ".join(f"{f:6.1%}" for f in fixed))
                rows.append([ds, sname, label, *n, chosen[name], pct(ok.mean()), pct(ci[0]), pct(ci[1]),
                             pct(said_same), *(pct(f) for f in fixed)])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "with_same.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    with (OUT / "with_same_results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "split", "map", "n_pairs", "n_A", "n_B", "n_same", "tolerance_chosen_on_dev",
                    "agree_pct", "ci95_lo", "ci95_hi", "map_says_same_pct",
                    "agree_pct_tol0.05", "agree_pct_tol0.10", "agree_pct_tol0.20"])
        w.writerows(rows)
    print(OUT)


if __name__ == "__main__":
    main()
