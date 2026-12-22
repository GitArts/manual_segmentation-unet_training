"""What happens when the "same" tolerance d grows.

For every map and d = 0.000 .. 0.300 (step 0.005), on the TEST half of the
hand-placed pairs (both points on GT cloud), three-class scoring as in
three_class_all.py:
  overall agreement, correct when you said A or B, correct when you said
  "same", and how often the map says "same".
The dev half curve of the overall score is drawn too (dashed), with the
dev-chosen d marked.

Output (new files): output/transparency_pairs/three_class/
  d_sweep.csv, d_sweep.png

  python paper/d_sweep.py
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CENTERS, CKPT, maps_for  # noqa: E402
from dark_point_features import load_rgb, split_of  # noqa: E402
from eval_transparency_pairs import on_gt_cloud  # noqa: E402
from fuse_unet_nrbr import geometric_fuse  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from three_class_all import GRID, K, MAPS, said  # noqa: E402
from two_branch import ALPHA  # noqa: E402
from two_branch_pos import clear_sky_profile, two_branch_pos, two_branch_raw  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "three_class"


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
        maps[key] = m

    def diffs(sub, name):
        return np.array([maps[(p["camera"], p["stem"])][name][tuple(p["a"])]
                         - maps[(p["camera"], p["stem"])][name][tuple(p["b"])] for p in sub])

    halves = {h: [p for p in pairs if split_of(p["camera"], p["stem"]) == h] for h in ("dev", "test")}
    ans = {h: np.array([p["answer"] for p in s]) for h, s in halves.items()}
    curves, rows = {}, []
    for name, (stage, label) in MAPS.items():
        dd = {h: diffs(s, name) for h, s in halves.items()}
        c = {"dev": [], "test": [], "ab": [], "same": [], "says_same": []}
        for d in GRID:
            for h in ("dev", "test"):
                c[h].append((said(dd[h], d) == ans[h]).mean())
            s, a = said(dd["test"], d), ans["test"]
            ab = a != "same"
            c["ab"].append((s[ab] == a[ab]).mean())
            c["same"].append((s[~ab] == "same").mean())
            c["says_same"].append((s == "same").mean())
            rows.append([stage, label, f"{d:.3f}", *(f"{100 * c[k][-1]:.1f}" for k in c)])
        c["chosen"] = float(GRID[int(np.argmax(c["dev"]))])
        curves[name] = c

    with (OUT / "d_sweep.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "map", "d", "dev_agree_pct", "test_agree_pct", "test_correct_when_you_A_or_B_pct",
                    "test_correct_when_you_same_pct", "test_map_says_same_pct"])
        w.writerows(rows)

    print(f"test half {len(halves['test'])} pairs; overall agreement (%) at d =")
    show = (0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3)
    print(f"  {'map':48s}" + "".join(f"{d:>7.2f}" for d in show) + "   dev-chosen")
    for name, (stage, label) in MAPS.items():
        c = curves[name]
        idx = [int(np.argmin(np.abs(GRID - d))) for d in show]
        print(f"  {stage + ': ' + label:48s}" + "".join(f"{100 * c['test'][i]:7.1f}" for i in idx)
              + f"   {c['chosen']:.3f}")

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    cmap = plt.get_cmap("tab10")
    panels = (("test", "Overall agreement, test half (dashed: dev half)"),
              ("ab", "Correct when you said A or B (test)"),
              ("same", "Correct when you said \"same\" (test)"),
              ("says_same", "How often the map says \"same\" (test)"))
    for (key, title), a in zip(panels, ax.ravel()):
        for i, (name, (stage, label)) in enumerate(MAPS.items()):
            c = curves[name]
            ls = "-" if stage == "after" else ":"
            lw = 2.2 if stage == "after" else 1.4
            a.plot(GRID, 100 * np.array(c[key]), ls, color=cmap(i), lw=lw, label=f"{stage}: {label}")
            if key == "test":
                a.plot(GRID, 100 * np.array(c["dev"]), "--", color=cmap(i), lw=0.7, alpha=0.6)
                j = int(np.argmax(c["dev"]))
                a.plot(GRID[j], 100 * c["test"][j], "o", color=cmap(i), ms=6)
        a.set_title(title, fontsize=10)
        a.set_xlabel("tolerance d (map says \"same\" when |value A - value B| < d)")
        a.set_ylabel("%")
        a.set_ylim(0, 101)
        a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Effect of the tolerance d. Test half: {len(halves['test'])} pairs "
                 f"({(ans['test'] == 'same').sum()} 'same'). Dots: d chosen on the dev half. "
                 f"Solid = after (two-branch), dotted = before.", fontsize=10)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    (OUT / "d_sweep.png").write_bytes(buf.getvalue())
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
