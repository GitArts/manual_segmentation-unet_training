"""Browse and fix the hand-labelled test masks in Seg_dataset (the GT we score).

Uses the existing brush editor (mask_editor.edit_mask_in_figure).
Before the first change to a mask, the original is copied to
Seg_dataset/<camera>/test/masks_orig/ (never overwritten). Every saved
change is logged in output/paper_metrics/gt_fixes.json.

Zoom:    mouse wheel over a panel (browse and edit). The brush keeps its size
         on screen: [ ] sets the size at full view, zooming in makes it finer
         (down to a single pixel).
Browse:  Right/n = next  Left/p = previous   e = edit   q = quit
Edit:    left-drag = paint   1 = sky  2 = cloud  0 = void   [ ] = brush size
         c = save   Esc = cancel
         (3 = sun, 4 = clouded sun also exist; the paper metrics treat
          clouded sun as cloud and sun as sky)

  python paper/fix_gt_masks.py                      # all test images
  python paper/fix_gt_masks.py --camera Riga
  python paper/fix_gt_masks.py --stem 20170516104630 --stem sky_20260724_133123
  python paper/fix_gt_masks.py --start 40           # start at image 40
  python paper/fix_gt_masks.py --resume             # open at the last saved mask
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

import mask_editor  # noqa: E402
from brier_test import CENTERS, DATA, disk_for  # noqa: E402
from segment_nrbr import overlay_labels  # noqa: E402

LOG = ROOT / "output" / "paper_metrics" / "gt_fixes.json"


def collect(cameras: list[str], stems: list[str]) -> list[tuple[str, Path]]:
    items = []
    for cam in cameras:
        for p in sorted((DATA / cam / "test" / "images").glob("*.png")):
            if not stems or p.stem in stems:
                items.append((cam, p))
    return items


def paint_area(camera: str, mask: np.ndarray) -> np.ndarray:
    cy, cx = CENTERS[camera]
    ys, xs = np.arange(64)[:, None], np.arange(64)[None, :]
    return (mask > 0) | disk_for(mask, np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2))


def save_mask(camera: str, stem: str, new: np.ndarray) -> None:
    masks = DATA / camera / "test" / "masks"
    backup = DATA / camera / "test" / "masks_orig"
    backup.mkdir(exist_ok=True)
    if not (backup / f"{stem}.png").exists():
        shutil.copy2(masks / f"{stem}.png", backup / f"{stem}.png")
    Image.fromarray(new.astype(np.uint8), mode="L").save(masks / f"{stem}.png")
    log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
    old = np.array(Image.open(backup / f"{stem}.png"))
    log.append({"camera": camera, "stem": stem, "time": datetime.now().isoformat(timespec="seconds"),
                "px_changed_vs_original": int((old != new).sum())})
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(log, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=["Skippd", "Riga", "all"], default="all")
    ap.add_argument("--stem", action="append", default=[])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="open at the last saved mask (from gt_fixes.json)")
    args = ap.parse_args()

    import matplotlib
    try:
        matplotlib.use("TkAgg")
    except Exception:
        pass
    import matplotlib.pyplot as plt

    cams = list(CENTERS) if args.camera == "all" else [args.camera]
    items = collect(cams, args.stem)
    if not items:
        raise SystemExit("no matching test images")
    if args.resume and LOG.exists():
        last = json.loads(LOG.read_text(encoding="utf-8"))[-1]
        keys = [(c, p.stem) for c, p in items]
        if (last["camera"], last["stem"]) in keys:
            args.start = keys.index((last["camera"], last["stem"]))
            print(f"resuming at {args.start + 1}/{len(items)}: {last['camera']} {last['stem']}")
    state = {"i": min(args.start, len(items) - 1), "editing": False, "quit": False}

    fig = plt.figure(figsize=(13, 6.5))
    axes = [fig.add_subplot(1, 2, k) for k in (1, 2)]

    def load(i: int):
        cam, p = items[i]
        rgb = np.array(Image.open(p).convert("RGB"))
        mask = np.array(Image.open(DATA / cam / "test" / "masks" / p.name))
        return cam, p.stem, rgb, mask

    def show() -> None:
        cam, stem, rgb, mask = load(state["i"])
        fixed = (DATA / cam / "test" / "masks_orig" / f"{stem}.png").exists()
        for a in axes:
            a.clear()
            a.set_xticks([])
            a.set_yticks([])
        axes[0].imshow(rgb)
        axes[0].set_title("photo")
        axes[1].imshow(overlay_labels(rgb, mask))
        axes[1].set_title("GT mask (blue sky, white cloud)" + ("   [EDITED]" if fixed else ""))
        fig.suptitle(f"{state['i'] + 1}/{len(items)}   {cam}  {stem}\n"
                     "Right/n next   Left/p previous   e edit   q quit", fontsize=11)
        fig.canvas.draw_idle()

    def edit() -> None:
        cam, stem, rgb, mask = load(state["i"])
        area = paint_area(cam, mask)
        mask_editor.train_valid_mask = lambda shape: area  # paint inside this camera's disk
        state["editing"] = True
        fig.suptitle("")
        new = mask_editor.edit_mask_in_figure(fig, axes, rgb, mask, float("nan"), float("nan"),
                                              title=f"{cam} {stem}")
        state["editing"] = False
        if new is not None and not np.array_equal(new, mask):
            save_mask(cam, stem, new)
            print(f"saved {cam} {stem}: {int((new != mask).sum())} px changed")
        else:
            print(f"no change {cam} {stem}")
        show()

    def on_key(event) -> None:
        if state["editing"]:
            return
        k = (event.key or "").lower()
        if k in ("right", "n"):
            state["i"] = min(state["i"] + 1, len(items) - 1)
            show()
        elif k in ("left", "p"):
            state["i"] = max(state["i"] - 1, 0)
            show()
        elif k == "e":
            edit()
        elif k == "q":
            state["quit"] = True
            plt.close(fig)

    # Brush keeps the same size on screen: the [ ] size is the size at full
    # view; zoomed in 2x it covers half as many mask pixels (down to 1 pixel).
    paint_orig = mask_editor._paint_disk

    def paint_scaled(labels, row, col, cls, radius, valid) -> None:
        edit_ax = [a for a in fig.axes if a.get_visible() and a.images and a not in axes]
        if edit_ax:
            x0, x1 = edit_ax[0].get_xlim()
            zoom = 64.0 / max(x1 - x0, 1e-6)
            radius = max(0, int(round(radius / zoom)))
        paint_orig(labels, row, col, cls, radius, valid)

    mask_editor._paint_disk = paint_scaled

    def on_scroll(event) -> None:
        # mouse wheel zooms the panel under the cursor (also in the editor)
        a = event.inaxes
        if a is None or event.xdata is None or not a.images:
            return
        f = 0.8 if event.button == "up" else 1.25
        x0, x1 = a.get_xlim()
        y0, y1 = a.get_ylim()
        w = min((x1 - x0) * f, 64.0)
        h = min((y0 - y1) * f, 64.0)  # image y axis points down
        cx = min(max(event.xdata, -0.5 + w / 2), 63.5 - w / 2)
        cy = min(max(event.ydata, -0.5 + h / 2), 63.5 - h / 2)
        a.set_xlim(cx - w / 2, cx + w / 2)
        a.set_ylim(cy + h / 2, cy - h / 2)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    show()
    plt.show()


if __name__ == "__main__":
    main()
