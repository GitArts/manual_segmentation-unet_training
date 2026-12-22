"""Three-class pair score for all maps, before and after the new formulas.

Each pair has three possible answers: A thicker, B thicker, same. The map
answers A if value(A) - value(B) >= d, B if <= -d, otherwise "same" (equal
values always count as "same"). Score 1 if it matches the annotator, else 0.
No half points.

The tolerance d (when two values count as "the same"):
  exact tie      d = 0: "same" only for exactly equal values
  dev-chosen d   per map, the d that scores best on the DEV half of the
                 hand-placed pairs (grid 0.000 .. 0.300, step 0.005)
  fixed d        0.05, 0.10, 0.20

Maps:
  before: NRBR binary, NRBR continuous (1-NRBR)/2 and fuse, U-Net,
          Seg+NRBR (1-NRBR)/2 and fuse
  after:  NRBR two-branch (raw brightness), NRBR two-branch position-
          corrected, and their Seg+NRBR versions (K = 0.5, C0 = 0.1)

Subsets: test half of the hand-placed pairs (held-out images, main),
dev half, all hand-placed pairs, script-placed pairs. Each for both cameras
and for SKIPP'D and Riga separately. Only pairs with both points on GT cloud.

Output (one new file, older results untouched):
  output/transparency_pairs/three_class/three_class_all.csv

  python paper/three_class_all.py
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
from two_branch import ALPHA, C0  # noqa: E402
from two_branch_pos import clear_sky_profile, two_branch_pos, two_branch_raw  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "three_class" / "three_class_all.csv"
K = 0.5
GRID = np.round(np.arange(0.0, 0.3001, 0.005), 3)
FIXED = (0.05, 0.10, 0.20)
MAPS = {  # key: (stage, label)
    "nrbr_binary": ("before", "NRBR binary"),
    "nrbr_cont_half": ("before", "NRBR continuous, (1-NRBR)/2"),
    "nrbr_cont_fuse": ("before", "NRBR continuous, fuse mapping"),
    "unet": ("before", "U-Net P(cloud)"),
    "seg_nrbr_half": ("before", "Seg+NRBR, (1-NRBR)/2"),
    "seg_nrbr_fuse": ("before", "Seg+NRBR, fuse mapping"),
    "two_branch": ("after", "NRBR two-branch, raw brightness"),
    "two_branch_pos": ("after", "NRBR two-branch, position-corrected"),
    "seg_two_branch": ("after", "Seg+NRBR two-branch, raw brightness"),
    "seg_two_branch_pos": ("after", "Seg+NRBR two-branch, position-corrected"),
}


def said(diff: np.ndarray, d: float) -> np.ndarray:
    return np.where((np.abs(diff) < d) | (diff == 0), "same", np.where(diff > 0, "A", "B"))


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
        m["two_branch"] = two_branch_raw(rgb, K)
        m["two_branch_pos"] = two_branch_pos(rgb, key[0], profs[key[0]], K)
        for k in ("two_branch", "two_branch_pos"):
            m[f"seg_{k}"] = geometric_fuse(prob, m[k].astype(np.float32), ALPHA).astype(np.float64)
        maps[key] = m

    def diffs(pairs, name):
        return np.array([maps[(p["camera"], p["stem"])][name][tuple(p["a"])]
                         - maps[(p["camera"], p["stem"])][name][tuple(p["b"])] for p in pairs])

    dev = [p for p in manual if split_of(p["camera"], p["stem"]) == "dev"]
    test = [p for p in manual if split_of(p["camera"], p["stem"]) == "test"]
    dev_ans = np.array([p["answer"] for p in dev])
    chosen = {}
    for name in MAPS:
        dd = diffs(dev, name)
        chosen[name] = float(GRID[int(np.argmax([(said(dd, d) == dev_ans).mean() for d in GRID]))])

    rules = [("exact tie (d = 0)", lambda n: 0.0), ("dev-chosen d", lambda n: chosen[n])] + \
            [(f"fixed d = {d:.2f}", lambda n, d=d: d) for d in FIXED]
    subsets = {"test half (held-out images, main)": test, "dev half (used to choose d)": dev,
               "all hand-placed pairs": manual, "script-placed pairs": script}
    rng = np.random.default_rng(0)
    pct = lambda x: "" if x != x else f"{100 * x:.1f}"  # noqa: E731
    rows = []
    for sname, subset in subsets.items():
        for ds in ("both", "Skippd", "Riga"):
            sub = [p for p in subset if ds == "both" or p["camera"] == ds]
            ans = np.array([p["answer"] for p in sub])
            n = [len(sub)] + [int((ans == a).sum()) for a in ("A", "B", "same")]
            for rule, dfun in rules:
                for name, (stage, label) in MAPS.items():
                    d = dfun(name)
                    s = said(diffs(sub, name), d)
                    ok = (s == ans).astype(float)
                    ci = boot(ok, rng)
                    per = [((s == ans) & (ans == a)).sum() / max((ans == a).sum(), 1) for a in ("A", "B", "same")]
                    rows.append([ds, sname, rule, stage, label, d, *n, pct(ok.mean()), pct(ci[0]), pct(ci[1]),
                                 *(pct(x) for x in per), pct((s == "same").mean())])
            if ds == "both" and sname.startswith("test"):
                print(f"\n{sname}, both cameras: {n[0]} pairs (A {n[1]}, B {n[2]}, same {n[3]})")
                print(f"  {'map':42s} {'exact tie':>10s} {'dev-chosen d':>16s}   d=0.05  d=0.10  d=0.20")
                for name, (stage, label) in MAPS.items():
                    vals = {r[2]: r[10] for r in rows if r[0] == ds and r[1] == sname and r[4] == label}
                    print(f"  {stage + ': ' + label:42s} {vals['exact tie (d = 0)']:>9s}% "
                          f"{vals['dev-chosen d']:>8s}% (d={chosen[name]:.3f})  "
                          + "  ".join(f"{vals[f'fixed d = {d:.2f}']:>5s}%" for d in FIXED))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "split", "same_rule", "stage", "map", "d", "n_pairs", "n_A", "n_B", "n_same",
                    "agree_pct", "ci95_lo", "ci95_hi", "correct_when_you_A_pct", "correct_when_you_B_pct",
                    "correct_when_you_same_pct", "map_says_same_pct"])
        w.writerows(rows)
    print(f"\n{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
