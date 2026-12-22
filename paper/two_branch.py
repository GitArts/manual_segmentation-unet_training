"""Two-branch thickness map: colour says "cloud or haze", darkness says "how thick".

Finding on the DEV half (dark_point_features.py): when you called the darker
point thicker, both points had about the same colour (grey vs grey); when you
called it thinner, the dark point was clearly bluer (haze). So:

    c    = NRBR fuse map, clip((0.10 - NRBR) / 0.40)      colour: 0 = sky / blue haze
    gate = min(1, c / C0)                                  0 for blue haze, 1 for grey/white cloud
    t    = (c + K * (1 - gray) * gate) / (1 + K)           darker grey cloud -> thicker

Blue haze and sky (c ~ 0) get no darkness bonus, so they stay the thinnest.
Between two cloud-coloured points the darker one gains K * (brightness gap);
it wins unless the colour difference is larger. No training: two fixed numbers.

K is chosen on the DEV half only (from a few round values); C0 = 0.1 is fixed.
Scores are reported on the TEST half (images never looked at), and on all.

  python paper/two_branch.py
"""
from __future__ import annotations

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
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CENTERS, CKPT, maps_for  # noqa: E402
from dark_point_features import load_rgb, split_of  # noqa: E402
from edge_agreement import gray  # noqa: E402
from eval_transparency_pairs import boot, on_gt_cloud  # noqa: E402
from fuse_unet_nrbr import geometric_fuse  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "two_branch"
C0 = 0.1
K_CANDIDATES = (0.25, 0.5, 1.0, 2.0)
ALPHA = 0.7
MIN_GAP = 0.03
TOL = 0.1


def two_branch(rgb: np.ndarray, k: float, c0: float = C0) -> np.ndarray:
    c = maps_for(rgb, np.zeros((64, 64), np.float32))["nrbr_cont_fuse"].astype(np.float64)
    gate = np.minimum(1.0, c / c0)
    return (c + k * (1.0 - gray(rgb)) * gate) / (1.0 + k)


def all_maps(rgb: np.ndarray, prob: np.ndarray, k: float) -> dict[str, np.ndarray]:
    m = maps_for(rgb, prob)
    t = two_branch(rgb, k)
    return {
        "nrbr_cont_fuse": m["nrbr_cont_fuse"].astype(np.float64),
        "two_branch": t,
        "seg_nrbr_fuse": m["seg_nrbr_fuse"].astype(np.float64),
        "seg_two_branch": geometric_fuse(prob, t.astype(np.float32), ALPHA).astype(np.float64),
        "unet": prob.astype(np.float64),
    }


def evaluate(pairs: list, maps: dict, rng) -> dict:
    """strict (A/B), tolerance TOL (A/B/same), and strict split by brightness."""
    out = {}
    for m in next(iter(maps.values()))[1]:
        strict, tol, by = [], [], {"brighter": [], "darker": [], "same_brightness": []}
        for p in pairs:
            rgb_gray, mp = maps[(p["camera"], p["stem"])][0], maps[(p["camera"], p["stem"])][1][m]
            a, b = tuple(p["a"]), tuple(p["b"])
            va, vb = mp[a], mp[b]
            said = "same" if abs(va - vb) < TOL else ("A" if va > vb else "B")
            tol.append(float(said == p["answer"]))
            if p["answer"] == "same":
                continue
            ok = 0.5 if va == vb else float((va > vb) == (p["answer"] == "A"))
            strict.append(ok)
            thick, thin = (a, b) if p["answer"] == "A" else (b, a)
            gap = rgb_gray[thin] - rgb_gray[thick]
            by["darker" if gap >= MIN_GAP else "brighter" if gap <= -MIN_GAP else "same_brightness"].append(ok)
        s, t = np.array(strict), np.array(tol)
        out[m] = {"strict": float(s.mean()), "strict_ci95": boot(s, rng), "n_ab": len(s),
                  f"tol_{TOL}": float(t.mean()), f"tol_{TOL}_ci95": boot(t, rng), "n": len(t),
                  **{f"strict_{g}": (float(np.mean(v)) if v else float("nan")) for g, v in by.items()},
                  **{f"n_{g}": len(v) for g, v in by.items()}}
    return out


def main() -> None:
    pairs = [p for p in json.loads(PAIRS_MANUAL.read_text(encoding="utf-8"))["pairs"]
             if p["answer"] in ("A", "B", "same") and on_gt_cloud(p)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    probs = {}
    for p in pairs:
        key = (p["camera"], p["stem"])
        if key not in probs:
            rgb = load_rgb(*key)
            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                probs[key] = (rgb, F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy())

    def maps_for_k(k):
        return {key: (gray(rgb), all_maps(rgb, prob, k)) for key, (rgb, prob) in probs.items()}

    dev = [p for p in pairs if split_of(p["camera"], p["stem"]) == "dev"]
    test = [p for p in pairs if split_of(p["camera"], p["stem"]) == "test"]
    rng = np.random.default_rng(0)

    print(f"pairs: dev {len(dev)}, test {len(test)}   (C0 = {C0})")
    print("choosing K on DEV only (strict agreement of two_branch):")
    dev_scores = {}
    for k in K_CANDIDATES:
        dev_scores[k] = evaluate(dev, maps_for_k(k), rng)["two_branch"]["strict"]
        print(f"  K = {k:<5} dev strict {dev_scores[k]:.1%}")
    k_best = max(dev_scores, key=dev_scores.get)
    print(f"-> K = {k_best}")

    maps = maps_for_k(k_best)
    result = {"C0": C0, "K": k_best, "dev_sweep": dev_scores}
    for name, subset in (("test", test), ("dev", dev), ("all", pairs)):
        r = evaluate(subset, maps, rng)
        result[name] = r
        print(f"\n{name.upper()} ({len(subset)} pairs)")
        print(f"{'map':16s} {'strict A/B':>20s} {'tol 0.1':>18s} {'bright=thick':>13s} {'dark=thick':>11s} {'same bright':>12s}")
        for m, e in r.items():
            print(f"{m:16s} {e['strict']:7.1%} [{e['strict_ci95'][0]:.0%},{e['strict_ci95'][1]:.0%}] n={e['n_ab']:<3d}"
                  f" {e['tol_0.1']:7.1%} [{e['tol_0.1_ci95'][0]:.0%},{e['tol_0.1_ci95'][1]:.0%}]"
                  f" {e['strict_brighter']:12.1%} {e['strict_darker']:10.1%} {e['strict_same_brightness']:11.1%}")
        print(f"(n: bright=thick {r['two_branch']['n_brighter']}, dark=thick {r['two_branch']['n_darker']}, "
              f"same brightness {r['two_branch']['n_same_brightness']})")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "two_branch.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    figure(probs, k_best)
    print(OUT)


def figure(probs: dict, k: float) -> None:
    keys = list(probs)[:: max(1, len(probs) // 6)][:6]
    fig, ax = plt.subplots(len(keys), 4, figsize=(9, 2.3 * len(keys)))
    for i, key in enumerate(keys):
        rgb, prob = probs[key]
        m = all_maps(rgb, prob, k)
        ax[i, 0].imshow(rgb)
        ax[i, 0].set_ylabel(f"{key[0]}\n{key[1][-12:]}", fontsize=7)
        cy, cx = CENTERS[key[0]]
        inside = np.hypot(np.arange(64)[:, None] - cy, np.arange(64)[None, :] - cx) <= 29
        for j, name in enumerate(("nrbr_cont_fuse", "two_branch", "seg_two_branch"), start=1):
            ax[i, j].imshow(np.where(inside, m[name], np.nan), cmap="viridis", vmin=0, vmax=1)
            if i == 0:
                ax[i, j].set_title(name, fontsize=9)
        if i == 0:
            ax[i, 0].set_title("photo", fontsize=9)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"Two-branch map (K = {k}, C0 = {C0}), outside the sky disk blank. Yellow = thick, dark = thin / sky.", fontsize=9)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    (OUT / "two_branch_examples.png").write_bytes(buf.getvalue())
    plt.close(fig)


if __name__ == "__main__":
    main()
