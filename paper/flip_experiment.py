"""Experiment: are dark clouds thick and bright clouds thin?

The NRBR fuse map tends to call bright / sunlit cloud thick and dark grey
cloud thin, while the hand labels often say the opposite. Test variants of the
map on the manual thickness pairs (both points on GT cloud):

  fuse            NRBR fuse map as it is: c = clip((0.10 - NRBR) / 0.40)
  fuse_flipped    the order is reversed for cloud values: c > EPS -> 1 + EPS - c.
                  Values <= EPS (sky or the thinnest cloud) are left as they are,
                  so they stay the lowest.
  darkness        values <= EPS left as they are, else EPS + (1 - EPS) * (1 - gray),
                  i.e. darker photo pixel = thicker cloud (NRBR only decides
                  what is near-sky).
  unet            U-Net P(cloud), for reference

Scores as in eval_transparency_pairs.py: strict (A/B answers only, ties = half)
and with tolerance d. Also split by camera.

  python paper/flip_experiment.py
  python paper/flip_experiment.py --eps 0.05
"""
from __future__ import annotations

import argparse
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

from brier_test import CKPT, maps_for  # noqa: E402
from edge_agreement import gray  # noqa: E402
from eval_transparency_pairs import boot, on_gt_cloud  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from transparency_pairs import SEG  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "flip_experiment"
TOLERANCES = (0.05, 0.10, 0.20)
VARIANTS = ("fuse", "fuse_flipped", "darkness", "unet")


def variants(rgb: np.ndarray, prob: np.ndarray, eps: float) -> dict[str, np.ndarray]:
    fuse = maps_for(rgb, prob)["nrbr_cont_fuse"].astype(np.float64)
    keep = fuse <= eps
    flipped = np.where(keep, fuse, 1.0 + eps - fuse)
    dark = np.where(keep, fuse, eps + (1.0 - eps) * (1.0 - gray(rgb)))
    return {"fuse": fuse, "fuse_flipped": flipped, "darkness": dark, "unet": prob.astype(np.float64)}


def score(values: list, answers: np.ndarray, rng) -> dict:
    va, vb = np.array(values).T
    diff = va - vb
    ab = answers != "same"
    want = np.where(answers == "A", 1.0, -1.0)
    strict = np.where(diff == 0, 0.5, (np.sign(diff) == want).astype(float))[ab]
    row = {"n_ab": int(ab.sum()), "n": len(answers), "strict": float(strict.mean()), "strict_ci95": boot(strict, rng)}
    for d in TOLERANCES:
        said = np.where(np.abs(diff) < d, "same", np.where(diff > 0, "A", "B"))
        ok = (said == answers).astype(float)
        row[f"tol_{d}"] = float(ok.mean())
        row[f"tol_{d}_ci95"] = boot(ok, rng)
        row[f"tol_{d}_says_same"] = float((said == "same").mean())
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=0.05)
    args = ap.parse_args()

    pairs = [p for p in json.loads(PAIRS_MANUAL.read_text(encoding="utf-8"))["pairs"]
             if p["answer"] in ("A", "B", "same") and on_gt_cloud(p)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    cache: dict = {}
    vals = {v: [] for v in VARIANTS}
    for p in pairs:
        key = (p["camera"], p["stem"])
        if key not in cache:
            rgb = np.array(Image.open(SEG / p["camera"] / "test" / "images" / f"{p['stem']}.png").convert("RGB"))
            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
            cache[key] = (rgb, variants(rgb, prob, args.eps))
        for v in VARIANTS:
            mp = cache[key][1][v]
            vals[v].append((float(mp[tuple(p["a"])]), float(mp[tuple(p["b"])])))

    answers = np.array([p["answer"] for p in pairs])
    cams = np.array([p["camera"] for p in pairs])
    rng = np.random.default_rng(0)
    result = {"eps": args.eps, "n_pairs": len(pairs), "all": {}, "by_camera": {}}
    print(f"eps = {args.eps}: {len(pairs)} pairs ({int((answers != 'same').sum())} A/B)")
    print(f"{'subset':8s} {'variant':14s} {'strict':>18s}" + "".join(f"  {'tol ' + str(d):>17s}" for d in TOLERANCES))
    for subset, sel in [("all", np.ones(len(pairs), bool))] + [(c, cams == c) for c in ("Skippd", "Riga")]:
        for v in VARIANTS:
            r = score([x for x, s in zip(vals[v], sel) if s], answers[sel], rng)
            (result["all"] if subset == "all" else result["by_camera"].setdefault(subset, {}))[v] = r
            line = f"{subset:8s} {v:14s} {r['strict']:6.1%} [{r['strict_ci95'][0]:.0%},{r['strict_ci95'][1]:.0%}]"
            for d in TOLERANCES:
                line += f"  {r[f'tol_{d}']:6.1%} s{r[f'tol_{d}_says_same']:.0%}".rjust(19)
            print(line)
        print()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"flip_eps{args.eps}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    figure(cache, args.eps)
    print(OUT)


def figure(cache: dict, eps: float) -> None:
    keys = list(cache)[:: max(1, len(cache) // 6)][:6]
    fig, ax = plt.subplots(len(keys), 4, figsize=(9, 2.3 * len(keys)))
    for i, key in enumerate(keys):
        rgb, mp = cache[key]
        ax[i, 0].imshow(rgb)
        ax[i, 0].set_ylabel(f"{key[0]}\n{key[1][-12:]}", fontsize=7)
        for j, v in enumerate(("fuse", "fuse_flipped", "darkness"), start=1):
            ax[i, j].imshow(mp[v], cmap="viridis", vmin=0, vmax=1)
            if i == 0:
                ax[i, j].set_title(v, fontsize=9)
        if i == 0:
            ax[i, 0].set_title("photo", fontsize=9)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"Map variants (values <= {eps} kept). Yellow = thick, dark = thin / sky.", fontsize=9)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    (OUT / f"flip_examples_eps{eps}.png").write_bytes(buf.getvalue())
    plt.close(fig)


if __name__ == "__main__":
    main()
