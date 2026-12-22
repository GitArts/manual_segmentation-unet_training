"""Where does a cloud map disagree with the hand-labelled thickness pairs?

Manual pairs (pick_pairs.py), both points on GT cloud, "unsure" dropped.
The map's call uses the tolerance d (default 0.1, as in the agreement table):
|value A - value B| < d -> "same", else the higher point.

Disagreement types:
  opposite      you said A, map says B (or the other way round)
  map_same      you said A or B, map says same (difference too small)
  map_differs   you said same, map says A or B

Also two figures where you agree (agree_ab, agree_same).
One figure per type: photo with A/B, the map with A/B, zooms of A and B
(2048 px JPEG for SKIPP'D), your answer and the map's values.

  python paper/pair_disagreements.py                       # nrbr_cont_fuse
  python paper/pair_disagreements.py --method seg_nrbr_fuse --tol 0.1
  python paper/pair_disagreements.py --method fuse_flipped     # or darkness
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CKPT, maps_for  # noqa: E402
from eval_transparency_pairs import on_gt_cloud  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from transparency_pairs import SEG, raw_jpg  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "disagreements"
N_SHOW = 8
TITLES = {
    "opposite": "OPPOSITE: you and the map picked different points",
    "map_same": "MAP SAYS SAME: you saw a difference, the map's difference is too small",
    "map_differs": "MAP SEES A DIFFERENCE: you said same",
    "agree_ab": "AGREE: you and the map picked the same thicker point",
    "agree_same": "AGREE: you and the map both say same",
}
DISAGREE = ("opposite", "map_same", "map_differs")


def zoom(small: np.ndarray, big, rc) -> np.ndarray:
    r, c = rc
    if big is not None:
        scale = big.size[0] / small.shape[1]
        cy, cx = (r + 0.5) * scale, (c + 0.5) * scale
        half = 6 * scale
        return np.array(big.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))))
    pad = np.pad(small, ((6, 6), (6, 6), (0, 0)))
    return pad[r: r + 13, c: c + 13]


def mark(ax, p) -> None:
    for key, color in (("a", "red"), ("b", "cyan")):
        r, c = p[key]
        ax.plot(c, r, "o", mfc="none", mec=color, ms=9, mew=2)
        ax.text(c + 1.5, r - 1.5, key.upper(), color=color, fontweight="bold", fontsize=9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="nrbr_cont_fuse")
    ap.add_argument("--tol", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eps", type=float, default=0.05, help="for fuse_flipped / darkness (flip_experiment.py)")
    args = ap.parse_args()

    pairs = [p for p in json.loads(PAIRS_MANUAL.read_text(encoding="utf-8"))["pairs"]
             if p["answer"] in ("A", "B", "same") and on_gt_cloud(p)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    cache: dict = {}
    groups: dict[str, list] = {k: [] for k in TITLES}
    agree = 0
    for p in pairs:
        key = (p["camera"], p["stem"])
        if key not in cache:
            rgb = np.array(Image.open(SEG / p["camera"] / "test" / "images" / f"{p['stem']}.png").convert("RGB"))
            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
            if args.method in ("fuse_flipped", "darkness"):
                from flip_experiment import variants
                cache[key] = (rgb, variants(rgb, prob, args.eps)[args.method])
            else:
                cache[key] = (rgb, maps_for(rgb, prob)[args.method])
        rgb, mp = cache[key]
        va, vb = float(mp[tuple(p["a"])]), float(mp[tuple(p["b"])])
        said = "same" if abs(va - vb) < args.tol else ("A" if va > vb else "B")
        q = {**p, "va": va, "vb": vb, "said": said}
        if said == p["answer"]:
            agree += 1
            groups["agree_same" if said == "same" else "agree_ab"].append(q)
        elif p["answer"] == "same":
            groups["map_differs"].append(q)
        elif said == "same":
            groups["map_same"].append(q)
        else:
            groups["opposite"].append(q)

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{args.method}, tolerance {args.tol}: {len(pairs)} pairs, agree {agree} ({agree / len(pairs):.0%})")
    summary = {"method": args.method, "tol": args.tol, "n_pairs": len(pairs), "agree": agree, "groups": {}}
    for g, items in groups.items():
        dist = [abs(q["va"] - q["vb"]) for q in items]
        by_answer = Counter(q["answer"] for q in items)
        by_cam = Counter(q["camera"] for q in items)
        print(f"  {g:12s} {len(items):4d} ({len(items) / len(pairs):.0%})  "
              f"median |map diff| {np.median(dist) if dist else float('nan'):.3f}  your answers {dict(by_answer)}  {dict(by_cam)}")
        summary["groups"][g] = {"n": len(items), "your_answers": dict(by_answer), "cameras": dict(by_cam),
                                "pairs": [{k: q[k] for k in ("id", "camera", "stem", "a", "b", "answer", "said", "va", "vb")}
                                          for q in items]}
        if not items:
            continue
        # most confident mistakes first for "opposite"/"map_differs", then a random mix
        if g in ("opposite", "map_differs", "agree_ab"):  # clearest map calls first
            items = sorted(items, key=lambda q: -abs(q["va"] - q["vb"]))
        rng = random.Random(args.seed)
        show = items[: N_SHOW // 2] + rng.sample(items[N_SHOW // 2:], min(N_SHOW // 2, max(0, len(items) - N_SHOW // 2)))
        figure(g, show, cache, args)
    (OUT / f"{args.method}_tol{args.tol}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(OUT)


def figure(group: str, items: list, cache: dict, args) -> None:
    fig, ax = plt.subplots(len(items), 4, figsize=(9.2, 2.35 * len(items)))
    ax = np.atleast_2d(ax)
    for i, q in enumerate(items):
        rgb, mp = cache[(q["camera"], q["stem"])]
        jpg = raw_jpg(q["camera"], q["stem"])
        big = Image.open(jpg).convert("RGB") if jpg else None
        ax[i, 0].imshow(rgb, interpolation="nearest")
        mark(ax[i, 0], q)
        ax[i, 0].set_ylabel(f"{q['camera']}\n{q['stem'][-12:]}", fontsize=7)
        ax[i, 1].imshow(mp, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        mark(ax[i, 1], q)
        for j, key, color in ((2, "a", "red"), (3, "b", "cyan")):
            crop = zoom(rgb, big, q[key])
            ax[i, j].imshow(crop, interpolation="nearest")
            h, w = crop.shape[:2]
            ax[i, j].plot(w / 2 - 0.5, h / 2 - 0.5, "+", color=color, ms=16, mew=2)
            val = q["va"] if key == "a" else q["vb"]
            ax[i, j].set_xlabel(f"{key.upper()}: map {val:.2f}", fontsize=8, color=color)
        ax[i, 1].set_xlabel(f"you: {q['answer']}   map: {q['said']}   (diff {q['va'] - q['vb']:+.2f})", fontsize=8)
        if i == 0:
            for j, t in enumerate(("photo", args.method, "A zoom", "B zoom")):
                ax[i, j].set_title(t, fontsize=9)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"{TITLES[group]}\n{args.method}, tolerance {args.tol}. Map: yellow = thick cloud, dark = thin/sky.",
                 fontsize=9)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    (OUT / f"{args.method}_{group}.png").write_bytes(buf.getvalue())
    plt.close(fig)


if __name__ == "__main__":
    main()
