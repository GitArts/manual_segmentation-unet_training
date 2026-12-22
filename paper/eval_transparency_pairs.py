"""How often each cloud map agrees with the hand-labelled thickness pairs.

Reads the hand-labelled pairs:
  --pairs random   pairs.json        (random points, transparency_pairs.py)  [default]
  --pairs manual   pairs_manual.json (points you placed, pick_pairs.py)
  --pairs both     both files together
"unsure" answers are dropped.
  --only-gt-cloud  keep only pairs with both points on hand-labelled cloud
                   (clouded sun counts as cloud), checked on the current masks

Two scores per map:
  strict   only pairs answered A or B. The map agrees when it gives the
           thicker point the higher value. Equal values count as half.
  with tolerance d   all A / B / same pairs. The map says "same" when its
           two values differ by less than d, else it picks the higher point.
           Reported for d = 0.05, 0.10, 0.20.

95% intervals are a bootstrap over pairs.

  python paper/eval_transparency_pairs.py --pairs manual
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from brier_test import CKPT, METHODS, maps_for  # noqa: E402
from segment_nrbr import LABEL_CLOUD, LABEL_SUN_CLOUDED  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from transparency_pairs import OUT as PAIRS, SEG  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT_DIR = ROOT / "output" / "transparency_pairs"
TOLERANCES = (0.05, 0.10, 0.20)
N_BOOT = 2000


def boot(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    if len(values) == 0:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def on_gt_cloud(p: dict) -> bool:
    mask = np.array(Image.open(SEG / p["camera"] / "test" / "masks" / f"{p['stem']}.png"))
    mask = mask[..., 0] if mask.ndim == 3 else mask
    cloud = (mask == LABEL_CLOUD) | (mask == LABEL_SUN_CLOUDED)
    return bool(cloud[tuple(p["a"])] and cloud[tuple(p["b"])])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", choices=["random", "manual", "both"], default="random")
    ap.add_argument("--only-gt-cloud", action="store_true")
    args = ap.parse_args()
    files = {"random": [PAIRS], "manual": [PAIRS_MANUAL], "both": [PAIRS, PAIRS_MANUAL]}[args.pairs]
    name = "agreement" + ("" if args.pairs == "random" else f"_{args.pairs}") + ("_gtcloud" if args.only_gt_cloud else "")
    out = OUT_DIR / f"{name}.json"
    pairs = [p for f in files for p in json.loads(f.read_text(encoding="utf-8"))["pairs"]
             if p["answer"] in ("A", "B", "same")]
    if args.only_gt_cloud:
        n_all = len(pairs)
        pairs = [p for p in pairs if on_gt_cloud(p)]
        print(f"both points on GT cloud: {len(pairs)} of {n_all}")
    counts = Counter(p["answer"] for p in pairs)
    print(f"usable pairs: {len(pairs)}  {dict(counts)}  from {len({p['stem'] for p in pairs})} images")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    maps_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    values = {m: [] for m in METHODS}  # (value at A, value at B)
    for p in pairs:
        key = (p["camera"], p["stem"])
        if key not in maps_cache:
            rgb = np.array(Image.open(SEG / p["camera"] / "test" / "images" / f"{p['stem']}.png").convert("RGB"))
            x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
            maps_cache[key] = maps_for(rgb, prob)
        for m in METHODS:
            mp = maps_cache[key][m]
            values[m].append((float(mp[tuple(p["a"])]), float(mp[tuple(p["b"])])))

    answers = np.array([p["answer"] for p in pairs])
    ab = answers != "same"
    rng = np.random.default_rng(0)
    result = {"only_gt_cloud": args.only_gt_cloud, "n_pairs": len(pairs), "answers": dict(counts), "methods": {}}
    header = f"{'method':16s} {'strict (A/B only)':>26s}" + "".join(f"  {'tol ' + str(d):>22s}" for d in TOLERANCES)
    print(header)
    for m in METHODS:
        va, vb = np.array(values[m]).T
        diff = va - vb
        # strict
        want = np.where(answers == "A", 1.0, -1.0)
        strict = np.where(diff == 0, 0.5, (np.sign(diff) == want).astype(float))[ab]
        row = {"strict": float(strict.mean()) if len(strict) else float("nan"), "strict_ci95": boot(strict, rng)}
        line = f"{m:16s} {row['strict']:7.1%} [{row['strict_ci95'][0]:.0%}, {row['strict_ci95'][1]:.0%}] n={len(strict):<4d}"
        for d in TOLERANCES:
            said = np.where(np.abs(diff) < d, "same", np.where(diff > 0, "A", "B"))
            ok = (said == answers).astype(float)
            row[f"tol_{d}"] = float(ok.mean())
            row[f"tol_{d}_ci95"] = boot(ok, rng)
            row[f"tol_{d}_says_same"] = float((said == "same").mean())
            line += f"  {ok.mean():6.1%} [{row[f'tol_{d}_ci95'][0]:.0%},{row[f'tol_{d}_ci95'][1]:.0%}] s{(said == 'same').mean():.0%}"
        result["methods"][m] = row
        print(line)
    print("(s = share of pairs the map calls 'same' at that tolerance)")
    result["pairs_files"] = [str(f) for f in files]
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
