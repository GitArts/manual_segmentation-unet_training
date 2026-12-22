"""Colour only as a gate: thickness from darkness only.

NRBR colour answers only "blue (sky / haze) or grey-white (cloud)?" in
absolute terms; it no longer adds to thickness. Thickness inside the gate is
darkness, with position-corrected brightness (two_branch_pos.flat_gray):

  gate_soft:  t = (1 - gray_flat) * min(1, c / C0)      (C0 = 0.1, as before)
  gate_hard:  t = (1 - gray_flat) * [c > 0]              (c > 0 <=> NRBR < 0.10)
  seg_gate_soft: P(cloud)^0.7 * gate_soft^0.3

Compared with the old fuse map and the two-branch position-corrected map
(K = 0.5). No parameter is tuned here. Scored like two_branch_pos.py:
test half, dev half, all hand-placed pairs (both points on GT cloud) and
script-placed pairs, plus the brighter / darker / same-brightness split.

Output (new folder, old results untouched):
  output/transparency_pairs/gate_only/gate_only_results.csv and .json

  python paper/gate_only.py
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
from transparency_pairs import OUT as PAIRS_SCRIPT  # noqa: E402
from two_branch import ALPHA, C0, evaluate  # noqa: E402
from two_branch_pos import clear_sky_profile, flat_gray, two_branch_pos  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "gate_only"
K = 0.5
NAMES = {
    "nrbr_cont_fuse": "NRBR continuous, fuse mapping (old)",
    "two_branch_pos": "NRBR two-branch, position-corrected (colour + darkness)",
    "gate_soft": "Colour as gate only, soft gate (darkness only)",
    "gate_hard": "Colour as gate only, hard gate (darkness only)",
    "seg_nrbr_fuse": "Seg+NRBR, fuse mapping (old)",
    "seg_two_branch_pos": "Seg+NRBR two-branch, position-corrected",
    "seg_gate_soft": "Seg + colour as gate only, soft gate",
    "unet": "U-Net P(cloud)",
}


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
        m = maps_for(rgb, prob)
        c = m["nrbr_cont_fuse"].astype(np.float64)
        dark = 1.0 - flat_gray(rgb, key[0], profs[key[0]])
        soft = dark * np.minimum(1.0, c / C0)
        tb = two_branch_pos(rgb, key[0], profs[key[0]], K)
        f = lambda a: geometric_fuse(prob, a.astype(np.float32), ALPHA).astype(np.float64)  # noqa: E731
        maps[key] = (gray(rgb), {
            "nrbr_cont_fuse": c, "two_branch_pos": tb, "gate_soft": soft,
            "gate_hard": dark * (c > 0), "seg_nrbr_fuse": m["seg_nrbr_fuse"].astype(np.float64),
            "seg_two_branch_pos": f(tb), "seg_gate_soft": f(soft), "unet": prob.astype(np.float64),
        })

    subsets = {
        "test half (held-out images)": [p for p in manual if split_of(p["camera"], p["stem"]) == "test"],
        "dev half": [p for p in manual if split_of(p["camera"], p["stem"]) == "dev"],
        "all hand-placed pairs": manual,
        "script-placed pairs": script,
    }
    rng = np.random.default_rng(0)
    pct = lambda x: "" if x != x else f"{100 * x:.1f}"  # noqa: E731
    rows, result = [], {}
    for name, subset in subsets.items():
        for ds in ("both", "Skippd", "Riga"):
            sub = [p for p in subset if ds == "both" or p["camera"] == ds]
            r = evaluate(sub, maps, rng)
            result[f"{name} | {ds}"] = r
            print(f"\n[{ds}] {name} ({len(sub)} pairs; A/B {r['unet']['n_ab']}: bright=thick "
                  f"{r['unet']['n_brighter']}, dark=thick {r['unet']['n_darker']}, "
                  f"same brightness {r['unet']['n_same_brightness']})")
            for m, label in NAMES.items():
                e = r[m]
                print(f"  {label:58s} {e['strict']:6.1%}   bright=thick {e['strict_brighter']:6.1%}"
                      f"   dark=thick {e['strict_darker']:6.1%}   same {e['strict_same_brightness']:6.1%}")
                rows.append([ds, name, label, pct(e["strict"]), pct(e["strict_ci95"][0]), pct(e["strict_ci95"][1]),
                             e["n_ab"], pct(e["strict_brighter"]), e["n_brighter"], pct(e["strict_darker"]),
                             e["n_darker"], pct(e["strict_same_brightness"]), e["n_same_brightness"]])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate_only.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    with (OUT / "gate_only_results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "split", "map", "strict_agree_pct", "strict_ci95_lo", "strict_ci95_hi", "n_ab_pairs",
                    "brighter_is_thicker_agree_pct", "n_brighter", "darker_is_thicker_agree_pct", "n_darker",
                    "same_brightness_agree_pct", "n_same_brightness"])
        w.writerows(rows)
    print(OUT)


if __name__ == "__main__":
    main()
