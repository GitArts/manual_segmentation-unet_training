"""Thickness pairs with points you place yourself (cloudy test images only).

Cloudy = at least MIN_CLOUD_PX hand-labelled cloud pixels (clouded sun counts
as cloud) in the current Seg_dataset test mask. Images come in a fixed
shuffled order (seed 0), so no camera or day comes first.

  python paper/pick_pairs.py            # opens where you stopped last time

Mouse:  left click on the image = place A, second click = place B
        wheel = zoom the image (clicks still land on the right pixel)
Keys:   a = A thicker   b = B thicker   s = same   x = can't tell
        (answer saves the pair, then you can place the next A)
        Esc = clear the points being placed   u = delete last pair on this image
        m = show/hide the GT mask   Right/n = next image   Left/p = previous
        q = save and quit
Saves after every change.

Review / edit saved answers (old answer kept as answer_old; d = delete):
  python paper/pick_pairs.py --review                       # all pairs
  python paper/pick_pairs.py --review --group opposite      # only where the fuse map disagrees
  (groups: disagree, opposite, map_same, map_differs, agree_ab, agree_same)

Output: manual_segmentation/output/transparency_pairs/pairs_manual.json
Score with: python paper/eval_transparency_pairs.py --pairs manual
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

from segment_nrbr import overlay_labels  # noqa: E402
from transparency_pairs import LABEL_CLOUD, LABEL_SUN_CLOUDED, MIN_CLOUD_PX, SEG, load_mask, raw_jpg  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "pairs_manual.json"
ANSWER_KEYS = {"a": "A", "b": "B", "s": "same", "x": "unsure"}
SEED = 0


def cloudy_items() -> list[tuple[str, str]]:
    items = []
    for camera in ("Skippd", "Riga"):
        for p in sorted((SEG / camera / "test" / "images").glob("*.png")):
            mask = load_mask(camera, p.stem)
            if ((mask == LABEL_CLOUD) | (mask == LABEL_SUN_CLOUDED)).sum() >= MIN_CLOUD_PX:
                items.append((camera, p.stem))
    random.Random(SEED).shuffle(items)
    return items


def main() -> None:
    import matplotlib
    try:
        matplotlib.use("TkAgg")
    except Exception:
        pass
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    items = cloudy_items()
    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"seed": SEED, "pos": 0, "pairs": []}
    pairs = data["pairs"]
    st = {"pos": min(data.get("pos", 0), len(items) - 1), "pts": [], "mask": False, "cache": {}}
    print(f"{len(items)} cloudy test images, {len(pairs)} pairs so far, opening image {st['pos'] + 1}")

    our_keys = {"a", "b", "s", "x", "u", "m", "n", "p", "q", "left", "right", "escape"}
    for name, keys in plt.rcParams.items():
        if name.startswith("keymap.") and isinstance(keys, list):
            for k in list(keys):
                if k in our_keys:
                    keys.remove(k)

    fig = plt.figure(figsize=(14, 7))
    ax_img = fig.add_axes([0.02, 0.17, 0.46, 0.70])
    ax_a = fig.add_axes([0.51, 0.30, 0.22, 0.50])
    ax_b = fig.add_axes([0.76, 0.30, 0.22, 0.50])

    def save() -> None:
        data["pos"] = st["pos"]
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def current():
        cam, stem = items[st["pos"]]
        key = (cam, stem)
        if key not in st["cache"]:
            small = np.array(Image.open(SEG / cam / "test" / "images" / f"{stem}.png").convert("RGB"))
            jpg = raw_jpg(cam, stem)
            big = Image.open(jpg).convert("RGB") if jpg else None
            st["cache"] = {key: (small, big, load_mask(cam, stem))}
        return (cam, stem, *st["cache"][key])

    def zoom(small, big, rc) -> np.ndarray:
        r, c = rc
        if big is not None:
            scale = big.size[0] / small.shape[1]
            cy, cx = (r + 0.5) * scale, (c + 0.5) * scale
            half = 6 * scale
            return np.array(big.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))))
        pad = np.pad(small, ((6, 6), (6, 6), (0, 0)))
        return pad[r: r + 13, c: c + 13]

    def show(keep_view: bool = True) -> None:
        cam, stem, small, big, mask = current()
        xl, yl = ax_img.get_xlim(), ax_img.get_ylim()
        had_image = bool(ax_img.images)
        ax_img.clear()
        ax_img.imshow(overlay_labels(small, mask) if st["mask"] else small, interpolation="nearest")
        if keep_view and had_image:
            ax_img.set_xlim(xl)
            ax_img.set_ylim(yl)
        mine = [p for p in pairs if p["camera"] == cam and p["stem"] == stem]
        for k, p in enumerate(mine, start=1):
            (ra, ca), (rb, cb) = p["a"], p["b"]
            ax_img.plot([ca, cb], [ra, rb], "-", color="yellow", lw=0.8, alpha=0.7)
            ax_img.plot(ca, ra, "o", mfc="none", mec="red", ms=6, mew=1)
            ax_img.plot(cb, rb, "o", mfc="none", mec="cyan", ms=6, mew=1)
            ax_img.text((ca + cb) / 2, (ra + rb) / 2, f"{k}:{p['answer']}", color="yellow", fontsize=7)
        for i, rc in enumerate(st["pts"]):
            color = "red" if i == 0 else "cyan"
            ax_img.plot(rc[1], rc[0], "o", mfc="none", mec=color, ms=12, mew=2.5)
            ax_img.text(rc[1] + 1.2, rc[0] - 1.2, "AB"[i], color=color, fontweight="bold", fontsize=12)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for ax, i, color in ((ax_a, 0, "red"), (ax_b, 1, "cyan")):
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
            if i < len(st["pts"]):
                crop = zoom(small, big, st["pts"][i])
                ax.imshow(crop, interpolation="nearest")
                h, w = crop.shape[:2]
                ax.plot(w / 2 - 0.5, h / 2 - 0.5, "+", color=color, ms=20, mew=2)
            ax.set_title(f"{'AB'[i]} zoom", color=color)
        step = ("click point A" if not st["pts"] else "click point B" if len(st["pts"]) == 1
                else "which is THICKER?  a / b / s (same) / x (can't tell)")
        fig.suptitle(
            f"image {st['pos'] + 1}/{len(items)}   {cam} {stem}   pairs here: {len(mine)}   total pairs: {len(pairs)}\n"
            f">> {step}      (Esc clear  u undo  m mask  wheel zoom  Right/Left image  q quit)",
            fontsize=11)
        fig.canvas.draw_idle()

    def answer(ans: str) -> None:
        if len(st["pts"]) < 2:
            return
        cam, stem, _, _, mask = current()
        a, b = st["pts"]
        cloud = (mask == LABEL_CLOUD) | (mask == LABEL_SUN_CLOUDED)
        pairs.append({
            "id": len(pairs), "camera": cam, "stem": stem, "a": list(a), "b": list(b), "answer": ans,
            "source": "manual", "a_on_gt_cloud": bool(cloud[tuple(a)]), "b_on_gt_cloud": bool(cloud[tuple(b)]),
        })
        st["pts"] = []
        save()
        show()

    def go(step: int) -> None:
        st["pos"] = int(np.clip(st["pos"] + step, 0, len(items) - 1))
        st["pts"] = []
        save()
        ax_img.clear()  # new image: reset zoom
        show(keep_view=False)

    def on_key(event) -> None:
        k = (event.key or "").lower()
        if k in ANSWER_KEYS:
            answer(ANSWER_KEYS[k])
        elif k == "escape":
            st["pts"] = []
            show()
        elif k == "u":
            cam, stem = items[st["pos"]]
            idx = [i for i, p in enumerate(pairs) if p["camera"] == cam and p["stem"] == stem]
            if idx:
                pairs.pop(idx[-1])
                for i, p in enumerate(pairs):
                    p["id"] = i
                save()
                show()
        elif k == "m":
            st["mask"] = not st["mask"]
            show()
        elif k in ("right", "n"):
            go(1)
        elif k in ("left", "p"):
            go(-1)
        elif k == "q":
            save()
            plt.close(fig)

    def on_click(event) -> None:
        if event.inaxes is not ax_img or event.button != 1 or event.xdata is None:
            return
        if len(st["pts"]) >= 2:
            st["pts"] = []
        r, c = int(round(event.ydata)), int(round(event.xdata))
        if 0 <= r < 64 and 0 <= c < 64:
            st["pts"].append((r, c))
            show()

    def on_scroll(event) -> None:
        if event.inaxes is not ax_img or event.xdata is None:
            return
        f = 0.8 if event.button == "up" else 1.25
        x0, x1 = ax_img.get_xlim()
        y0, y1 = ax_img.get_ylim()
        w = min((x1 - x0) * f, 64.0)
        h = min((y0 - y1) * f, 64.0)
        cx = min(max(event.xdata, -0.5 + w / 2), 63.5 - w / 2)
        cy = min(max(event.ydata, -0.5 + h / 2), 63.5 - h / 2)
        ax_img.set_xlim(cx - w / 2, cx + w / 2)
        ax_img.set_ylim(cy + h / 2, cy - h / 2)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("scroll_event", on_scroll)

    class _Ev:
        def __init__(self, key: str) -> None:
            self.key = key

    specs = [("A thicker (a)", "a", "#ffd6d6"), ("B thicker (b)", "b", "#d6f6ff"), ("Same (s)", "s", "0.92"),
             ("Can't tell (x)", "x", "0.92"), ("Undo pair (u)", "u", "0.85"), ("Mask (m)", "m", "0.85"),
             ("< Image", "left", "0.85"), ("Image >", "right", "0.85"), ("Save & quit (q)", "q", "0.85")]
    width, gap, left = 0.1, 0.008, 0.02
    buttons = []
    for i, (text, key, color) in enumerate(specs):
        bax = fig.add_axes([left + i * (width + gap), 0.03, width, 0.07])
        btn = Button(bax, text, color=color, hovercolor="0.75")
        btn.on_clicked(lambda _e, k=key: on_key(_Ev(k)))
        buttons.append(btn)
    fig._pick_buttons = buttons

    show(keep_view=False)
    plt.show()
    save()
    print(f"saved {len(pairs)} pairs -> {OUT}")


def big_zoom(small: np.ndarray, big, rc) -> np.ndarray:
    r, c = rc
    if big is not None:
        scale = big.size[0] / small.shape[1]
        cy, cx = (r + 0.5) * scale, (c + 0.5) * scale
        half = 6 * scale
        return np.array(big.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))))
    pad = np.pad(small, ((6, 6), (6, 6), (0, 0)))
    return pad[r: r + 13, c: c + 13]


def review(group: str, method: str, start: int) -> None:
    """Step through saved pairs and change or delete answers."""
    import shutil

    import matplotlib
    try:
        matplotlib.use("TkAgg")
    except Exception:
        pass
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    data = json.loads(OUT.read_text(encoding="utf-8"))
    pairs = data["pairs"]
    backup = OUT.with_name("pairs_manual_before_review.json")
    if not backup.exists():
        shutil.copy2(OUT, backup)

    order = list(range(len(pairs)))
    if group != "all":
        dis = ROOT / "output" / "transparency_pairs" / "disagreements" / f"{method}_tol0.1.json"
        groups = json.loads(dis.read_text(encoding="utf-8"))["groups"]
        names = ("opposite", "map_same", "map_differs") if group == "disagree" else (group,)
        want = {(q["camera"], q["stem"], tuple(q["a"]), tuple(q["b"])) for g in names for q in groups[g]["pairs"]}
        order = [i for i, p in enumerate(pairs) if (p["camera"], p["stem"], tuple(p["a"]), tuple(p["b"])) in want]
    if not order:
        raise SystemExit("no pairs to review")
    st = {"k": min(start, len(order) - 1), "cache": {}}
    print(f"reviewing {len(order)} pairs ({group}); backup of the answers before review: {backup}")

    for name, keys in plt.rcParams.items():
        if name.startswith("keymap.") and isinstance(keys, list):
            for k in list(keys):
                if k in {"a", "b", "s", "x", "d", "q", "left", "right"}:
                    keys.remove(k)

    fig = plt.figure(figsize=(14, 7))
    ax_img = fig.add_axes([0.02, 0.17, 0.40, 0.68])
    ax_a = fig.add_axes([0.45, 0.25, 0.26, 0.58])
    ax_b = fig.add_axes([0.73, 0.25, 0.26, 0.58])

    def save() -> None:
        OUT.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def show() -> None:
        p = pairs[order[st["k"]]]
        key = (p["camera"], p["stem"])
        if key not in st["cache"]:
            small = np.array(Image.open(SEG / p["camera"] / "test" / "images" / f"{p['stem']}.png").convert("RGB"))
            jpg = raw_jpg(*key)
            st["cache"] = {key: (small, Image.open(jpg).convert("RGB") if jpg else None)}
        small, big = st["cache"][key]
        for ax in (ax_img, ax_a, ax_b):
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
        ax_img.imshow(small, interpolation="nearest")
        for i, (k, color) in enumerate((("a", "red"), ("b", "cyan"))):
            r, c = p[k]
            ax_img.plot(c, r, "o", mfc="none", mec=color, ms=12, mew=2.5)
            ax_img.text(c + 1.2, r - 1.2, k.upper(), color=color, fontweight="bold", fontsize=12)
            ax = (ax_a, ax_b)[i]
            crop = big_zoom(small, big, p[k])
            ax.imshow(crop, interpolation="nearest")
            h, w = crop.shape[:2]
            ax.plot(w / 2 - 0.5, h / 2 - 0.5, "+", color=color, ms=20, mew=2)
            ax.set_title(f"{k.upper()} zoom", color=color)
        old = f"   (was {p['answer_old']})" if "answer_old" in p else ""
        fig.suptitle(f"pair {st['k'] + 1}/{len(order)}   {p['camera']} {p['stem']}\n"
                     f"YOUR ANSWER: {p['answer']}{old}      a / b / s / x = change   d = delete   "
                     f"Right/Left = next/previous   q = quit", fontsize=11)
        fig.canvas.draw_idle()

    def set_answer(ans: str) -> None:
        p = pairs[order[st["k"]]]
        if ans != p["answer"]:
            p.setdefault("answer_old", p["answer"])
            p["answer"] = ans
            save()
        step(1)

    def step(n: int) -> None:
        st["k"] = int(np.clip(st["k"] + n, 0, len(order) - 1))
        show()

    def on_key(event) -> None:
        k = (event.key or "").lower()
        if k in ANSWER_KEYS:
            set_answer(ANSWER_KEYS[k])
        elif k == "d":
            set_answer("deleted")
        elif k in ("right", "n"):
            step(1)
        elif k in ("left", "p"):
            step(-1)
        elif k == "q":
            save()
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)

    class _Ev:
        def __init__(self, key: str) -> None:
            self.key = key

    specs = [("A thicker (a)", "a", "#ffd6d6"), ("B thicker (b)", "b", "#d6f6ff"), ("Same (s)", "s", "0.92"),
             ("Can't tell (x)", "x", "0.92"), ("Delete (d)", "d", "#f0c0c0"), ("< Back", "left", "0.85"),
             ("Next >", "right", "0.85"), ("Save & quit (q)", "q", "0.85")]
    width, gap, left = 0.112, 0.008, 0.02
    buttons = []
    for i, (text, key, color) in enumerate(specs):
        bax = fig.add_axes([left + i * (width + gap), 0.03, width, 0.07])
        btn = Button(bax, text, color=color, hovercolor="0.75")
        btn.on_clicked(lambda _e, k=key: on_key(_Ev(k)))
        buttons.append(btn)
    fig._review_buttons = buttons
    show()
    plt.show()
    save()
    changed = sum("answer_old" in p for p in pairs)
    print(f"saved. pairs with a changed answer: {changed}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--review", action="store_true", help="step through saved pairs to change or delete answers")
    ap.add_argument("--group", default="all",
                    help="with --review: all | disagree | opposite | map_same | map_differs | agree_ab | agree_same")
    ap.add_argument("--method", default="nrbr_cont_fuse", help="whose disagreements (pair_disagreements.py output)")
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()
    if args.review:
        review(args.group, args.method, args.start)
    else:
        main()
