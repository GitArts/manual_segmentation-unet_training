"""NRBR binary scored as three classes: A thicker / B thicker / same.

The map's answer: A if value(A) > value(B), B if lower, "same" if equal
(a tie). Score 1 when it matches the annotator's answer, otherwise 0 - so a
tie scores 1 when the annotator said "same".

Hand-placed pairs, both points on GT cloud. Prints the 3x3 table
(annotator vs map) for both cameras and each camera, and draws examples of
the wrong answers in three groups:
  map "same",  you A/B        (binary sees no difference)
  map A/B,     you the other  (binary picks the wrong point)
  map A/B,     you "same"     (binary sees a difference you did not)

Output (new folder): output/transparency_pairs/binary_3class/
  binary_3class.csv, wrong_<group>.png

  python paper/binary_3class.py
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import maps_for  # noqa: E402
from dark_point_features import load_rgb  # noqa: E402
from eval_transparency_pairs import on_gt_cloud  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "binary_3class"
CLASSES = ("A", "B", "same")
PER_FIG = 12


def main() -> None:
    pairs = [p for p in json.loads(PAIRS_MANUAL.read_text(encoding="utf-8"))["pairs"]
             if p["answer"] in CLASSES and on_gt_cloud(p)]
    cache: dict = {}
    for p in pairs:
        key = (p["camera"], p["stem"])
        if key not in cache:
            rgb = load_rgb(*key)
            cache[key] = (rgb, maps_for(rgb, np.zeros((64, 64), np.float32))["nrbr_binary"])
        b = cache[key][1]
        va, vb = float(b[tuple(p["a"])]), float(b[tuple(p["b"])])
        p["_map"] = "same" if va == vb else ("A" if va > vb else "B")
        p["_va"], p["_vb"] = va, vb

    rows = []
    for ds in ("both", "Skippd", "Riga"):
        sub = [p for p in pairs if ds == "both" or p["camera"] == ds]
        ok = np.mean([p["_map"] == p["answer"] for p in sub])
        print(f"\n[{ds}] {len(sub)} pairs, 3-class agreement {ok:.1%}")
        print(f"  {'you vs binary':14s}" + "".join(f"{c:>8s}" for c in CLASSES) + "   total  correct")
        for a in CLASSES:
            row = [sum(p["answer"] == a and p["_map"] == m for p in sub) for m in CLASSES]
            tot = sum(row)
            print(f"  {a:14s}" + "".join(f"{x:8d}" for x in row) + f"{tot:8d}  {row[CLASSES.index(a)] / max(tot, 1):6.1%}")
            rows.append([ds, a, *row, tot, f"{100 * row[CLASSES.index(a)] / max(tot, 1):.1f}"])
        rows.append([ds, "all", "", "", "", len(sub), f"{100 * ok:.1f}"])

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "binary_3class.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "your_answer", "binary_says_A", "binary_says_B", "binary_says_same", "n", "correct_pct"])
        w.writerows(rows)

    groups = {
        "binary_same_you_AB": [p for p in pairs if p["_map"] == "same" and p["answer"] != "same"],
        "binary_wrong_point": [p for p in pairs if p["_map"] in "AB" and p["answer"] in "AB" and p["_map"] != p["answer"]],
        "binary_AB_you_same": [p for p in pairs if p["_map"] != "same" and p["answer"] == "same"],
    }
    rng = np.random.default_rng(0)
    for name, group in groups.items():
        print(f"{name}: {len(group)} pairs")
        if not group:
            continue
        pick = [group[i] for i in sorted(rng.choice(len(group), min(PER_FIG, len(group)), replace=False))]
        cols = 3
        nrow = (len(pick) + cols - 1) // cols
        fig, ax = plt.subplots(nrow, 2 * cols, figsize=(2.0 * 2 * cols, 2.3 * nrow + 0.5), squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        for i, p in enumerate(pick):
            rgb, b = cache[(p["camera"], p["stem"])]
            r, c = divmod(i, cols)
            for j, (img, kw) in enumerate(((rgb, {}), (b, {"cmap": "gray", "vmin": 0, "vmax": 1}))):
                a = ax[r, 2 * c + j]
                a.imshow(img, **kw)
                for lab, pt, col in (("A", p["a"], "red"), ("B", p["b"], "cyan")):
                    a.scatter([pt[1]], [pt[0]], s=40, facecolors="none", edgecolors=col, linewidths=1.5)
                    a.text(pt[1] + 2, pt[0] - 2, lab, color=col, fontsize=8, weight="bold")
            ax[r, 2 * c].set_title(f"{p['camera']} {p['stem'][-10:]}\nyou: {p['answer']}", fontsize=7)
            ax[r, 2 * c + 1].set_title(f"binary A={p['_va']:.0f} B={p['_vb']:.0f}\nbinary: {p['_map']}", fontsize=7)
        fig.suptitle(f"NRBR binary wrong answers: {name.replace('_', ' ')} "
                     f"({len(pick)} of {len(group)} shown). Binary map: white = cloud, black = sky.", fontsize=9)
        fig.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=110)
        (OUT / f"wrong_{name}.png").write_bytes(buf.getvalue())
        plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
