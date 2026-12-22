"""Point pairs for judging cloud thickness by hand.

Step 1, make the pairs (random, so no method is favoured):
  python paper/transparency_pairs.py make --images 50 --pairs 10

  Both points of a pair sit on hand-labelled cloud in a Seg_dataset test
  image, 4 to 15 px apart on the 64 px grid.

Step 2, label them:
  python paper/transparency_pairs.py label

  The window shows the image with A (red) and B (cyan), plus a zoom of each
  point (from the 2048 px JPEG when it exists, SKIPP'D only).
  Keys:  a = A thicker   b = B thicker   s = about the same
         x = can't tell (skipped later)   left = back   q = save and quit
  Answers save after every key, so you can stop and continue later.

Output: manual_segmentation/output/transparency_pairs/pairs.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LACISE = ROOT.parent
SEG = LACISE / "Seg_dataset"
RAW = LACISE / "CloudPred-PV" / "Data"
OUT = ROOT / "output" / "transparency_pairs" / "pairs.json"
LABEL_CLOUD = 2
LABEL_SUN_CLOUDED = 4
MIN_DIST, MAX_DIST = 4.0, 15.0
MIN_CLOUD_PX = 60
KEYS = {"a": "A", "b": "B", "s": "same", "x": "unsure"}


def test_items() -> list[tuple[str, str]]:
    items = []
    for camera in ("Skippd", "Riga"):
        for p in sorted((SEG / camera / "test" / "images").glob("*.png")):
            items.append((camera, p.stem))
    return items


def load_mask(camera: str, stem: str) -> np.ndarray:
    mask = np.array(Image.open(SEG / camera / "test" / "masks" / f"{stem}.png"))
    return mask[..., 0] if mask.ndim == 3 else mask


def raw_jpg(camera: str, stem: str) -> Path | None:
    if camera != "Skippd":
        return None
    path = RAW / f"{stem[:4]}_{stem[4:6]}_images_raw" / stem[4:6] / stem[6:8] / f"{stem}.jpg"
    return path if path.is_file() else None


def make(args) -> None:
    rng = random.Random(args.seed)
    candidates = []
    for camera, stem in test_items():
        mask = load_mask(camera, stem)
        cloud = (mask == LABEL_CLOUD) | (mask == LABEL_SUN_CLOUDED)
        if cloud.sum() >= MIN_CLOUD_PX:
            candidates.append((camera, stem, np.argwhere(cloud)))
    rng.shuffle(candidates)
    chosen = candidates[: args.images]

    pairs = []
    for camera, stem, pts in chosen:
        made, tries = 0, 0
        while made < args.pairs and tries < 5000:
            tries += 1
            a = pts[rng.randrange(len(pts))]
            b = pts[rng.randrange(len(pts))]
            d = float(np.hypot(*(a - b)))
            if MIN_DIST <= d <= MAX_DIST:
                pairs.append({
                    "id": len(pairs), "camera": camera, "stem": stem,
                    "a": [int(a[0]), int(a[1])], "b": [int(b[0]), int(b[1])],
                    "answer": None,
                })
                made += 1
    if OUT.exists() and not args.force:
        raise SystemExit(f"{OUT} exists (it may hold your answers). Use --force to overwrite.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"seed": args.seed, "pairs": pairs}, indent=1), encoding="utf-8")
    print(f"{len(pairs)} pairs from {len(chosen)} images ({len(candidates)} had enough cloud) -> {OUT}")


def label(args) -> None:
    import matplotlib
    try:
        matplotlib.use("TkAgg")
    except Exception:
        pass
    import matplotlib.pyplot as plt

    data = json.loads(OUT.read_text(encoding="utf-8"))
    pairs = data["pairs"]
    todo = [i for i, p in enumerate(pairs) if p["answer"] is None]
    state = {"pos": todo[0] if todo else 0}
    cache: dict[tuple[str, str], tuple[np.ndarray, Image.Image | None]] = {}

    fig = plt.figure(figsize=(13, 6))
    ax_img = fig.add_subplot(1, 3, 1)
    ax_a = fig.add_subplot(1, 3, 2)
    ax_b = fig.add_subplot(1, 3, 3)

    def images(camera: str, stem: str):
        key = (camera, stem)
        if key not in cache:
            small = np.array(Image.open(SEG / camera / "test" / "images" / f"{stem}.png").convert("RGB"))
            jpg = raw_jpg(camera, stem)
            big = Image.open(jpg).convert("RGB") if jpg else None
            cache.clear()
            cache[key] = (small, big)
        return cache[key]

    def zoom(small: np.ndarray, big, rc: list[int]) -> np.ndarray:
        r, c = rc
        if big is not None:
            scale = big.size[0] / small.shape[1]
            cy, cx = (r + 0.5) * scale, (c + 0.5) * scale
            half = 6 * scale
            return np.array(big.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))))
        pad = np.pad(small, ((6, 6), (6, 6), (0, 0)))
        return pad[r : r + 13, c : c + 13]

    def show() -> None:
        p = pairs[state["pos"]]
        small, big = images(p["camera"], p["stem"])
        for ax in (ax_img, ax_a, ax_b):
            ax.clear()
            ax.axis("off")
        ax_img.imshow(small, interpolation="nearest")
        ax_img.plot(p["a"][1], p["a"][0], "o", mfc="none", mec="red", ms=10, mew=2)
        ax_img.plot(p["b"][1], p["b"][0], "o", mfc="none", mec="cyan", ms=10, mew=2)
        ax_img.text(p["a"][1] + 2, p["a"][0] - 2, "A", color="red", fontweight="bold")
        ax_img.text(p["b"][1] + 2, p["b"][0] - 2, "B", color="cyan", fontweight="bold")
        for ax, key, color in ((ax_a, "a", "red"), (ax_b, "b", "cyan")):
            crop = zoom(small, big, p[key])
            ax.imshow(crop, interpolation="nearest")
            h, w = crop.shape[:2]
            ax.plot(w / 2 - 0.5, h / 2 - 0.5, "+", color=color, ms=18, mew=2)
            ax.set_title(f"{key.upper()} zoom", color=color)
        done = sum(q["answer"] is not None for q in pairs)
        fig.suptitle(
            f"pair {state['pos'] + 1}/{len(pairs)}   labelled {done}   {p['camera']} {p['stem']}   "
            f"answer: {p['answer']}\nWhich point is THICKER cloud?   a = A   b = B   s = same   x = can't tell   "
            f"left = back   q = quit",
            fontsize=10,
        )
        fig.canvas.draw_idle()

    def save() -> None:
        OUT.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def on_key(event) -> None:
        key = (event.key or "").lower()
        if key in KEYS:
            pairs[state["pos"]]["answer"] = KEYS[key]
            save()
            if state["pos"] < len(pairs) - 1:
                state["pos"] += 1
            show()
        elif key == "left":
            state["pos"] = max(0, state["pos"] - 1)
            show()
        elif key == "right":
            state["pos"] = min(len(pairs) - 1, state["pos"] + 1)
            show()
        elif key in ("q", "escape"):
            save()
            plt.close(fig)

    for k in ("s", "a", "q", "left", "right"):
        for name, keys in plt.rcParams.items():
            if name.startswith("keymap.") and isinstance(keys, list) and k in keys:
                keys.remove(k)
    fig.canvas.mpl_connect("key_press_event", on_key)

    from matplotlib.widgets import Button

    def press(key: str):
        class _Event:
            pass

        def handler(_):
            event = _Event()
            event.key = key
            on_key(event)

        return handler

    buttons = []
    specs = [
        ("A thicker  (a)", "a", "#ffd6d6"),
        ("B thicker  (b)", "b", "#d6f6ff"),
        ("Same  (s)", "s", "0.92"),
        ("Can't tell  (x)", "x", "0.92"),
        ("< Back", "left", "0.85"),
        ("Save & quit  (q)", "q", "0.85"),
    ]
    width, gap, left = 0.14, 0.012, 0.04
    for i, (text, key, color) in enumerate(specs):
        bax = fig.add_axes([left + i * (width + gap), 0.03, width, 0.08])
        btn = Button(bax, text, color=color, hovercolor="0.75")
        btn.on_clicked(press(key))
        buttons.append(btn)
    fig._label_buttons = buttons  # keep references alive

    fig.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.16, wspace=0.08)
    show()
    plt.show()
    done = sum(q["answer"] is not None for q in pairs)
    print(f"saved {done}/{len(pairs)} answers -> {OUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--images", type=int, default=50)
    m.add_argument("--pairs", type=int, default=10, help="Pairs per image")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--force", action="store_true")
    sub.add_parser("label")
    args = parser.parse_args()
    make(args) if args.cmd == "make" else label(args)


if __name__ == "__main__":
    main()
