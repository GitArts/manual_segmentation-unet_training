"""Option B: correct the thickness map near the sun with a clear-sky reference.

Near the sun even clear sky is white and bright (glare), so the colour part
(NRBR fuse c) says "cloud" and brightness is high. Reference from the TRAIN
split only: for GT clear-sky pixels, the median c and median gray at each
distance d from the sun (1 px bins). Then, per pixel at distance d:

    c_sun    = clip((c - c_ref(d)) / (1 - c_ref(d)), 0, 1)   only whiteness beyond clear-sky glare
    gray_sun = gray * g_ref(far) / g_ref(d)                  brightness relative to clear sky here
    c_ref(d) = max(0, median c(d) - median c(far)),   far = 15..20 px from the sun
so far from the sun nothing changes. These go into the position-corrected
two-branch formula (two_branch_pos.py, K = 0.5, C0 = 0.1).

Sun position: SKIPP'D from capture time (sun_glare_correct.sun_xy; seq_* frames
via the dataset_seq manifest), Riga from capture time with filenames in local
time (UTC+3, checked against the bright sun spot). If the time is unknown, the
brightest saturated spot is used; if there is none, no correction.

Test (test images, GT masks): pixels within NEAR px of the sun.
  sky mean     mean map value on GT sky near the sun   (lower is better)
  cloud mean   mean map value on GT cloud near the sun
  AUC          GT cloud vs GT sky near the sun          (higher is better)
Same far from the sun (> NEAR px) to check nothing else got worse, plus the
thickness-pair scores (hand-placed held-out half, script-placed pairs).

  python paper/sun_reference.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime, timedelta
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

from brier_test import CKPT, disk_for, maps_for  # noqa: E402
from dark_point_features import auc, load_rgb, split_of  # noqa: E402
from edge_agreement import gray, three_class  # noqa: E402
from eval_transparency_pairs import on_gt_cloud  # noqa: E402
from fuse_unet_nrbr import geometric_fuse  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from riga_cam import sun_rc_riga_64  # noqa: E402
from segment_nrbr import LABEL_CLOUD, LABEL_SKY  # noqa: E402
from skippd_io import datetime_from_filename  # noqa: E402
from sun_glare_correct import DEFAULT_DATASET, load_folder_times, resolve_time, sun_xy  # noqa: E402
from transparency_pairs import OUT as PAIRS_SCRIPT, SEG  # noqa: E402
from two_branch import ALPHA, C0, evaluate  # noqa: E402
from two_branch_pos import clear_sky_profile, flat_gray, radius_map  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "sun_reference"
K = 0.5
D_MAX = 25
FAR = (15, 20)
NEAR = 10
RIGA_UTC_OFFSET_H = 3
_FOLDER_TIMES = None


def capture_time(camera: str, stem: str) -> datetime | None:
    global _FOLDER_TIMES
    if camera == "Riga":
        return datetime.strptime(stem[4:19], "%Y%m%d_%H%M%S") - timedelta(hours=RIGA_UTC_OFFSET_H)
    m = re.match(r"seq_(\d+)_t_(\d+)$", stem)
    if m:
        if _FOLDER_TIMES is None:
            _FOLDER_TIMES = load_folder_times()
        return resolve_time(DEFAULT_DATASET / "images" / f"seq_{m.group(1)}" / f"t_{m.group(2)}.png",
                            folder_times=_FOLDER_TIMES)
    try:
        return datetime_from_filename(stem[:14])
    except ValueError:
        return None


def sun_rc(camera: str, stem: str, rgb: np.ndarray) -> tuple[float, float] | None:
    t = capture_time(camera, stem)
    if t is not None:
        r, c = sun_rc_riga_64(t) if camera == "Riga" else sun_xy(t)
        return float(r), float(c)
    g = gray(rgb)
    if g.max() < 0.95:
        return None
    ys, xs = np.where(g >= g.max() - 0.02)
    return float(ys.mean()), float(xs.mean())


def sun_dist(rc) -> np.ndarray:
    return np.hypot(np.arange(64)[:, None] - rc[0], np.arange(64)[None, :] - rc[1])


def build_reference(camera: str) -> dict:
    """Median c and gray of GT clear-sky pixels per 1 px distance from the sun (TRAIN split)."""
    cs = [[] for _ in range(D_MAX + 1)]
    gs = [[] for _ in range(D_MAX + 1)]
    for p in sorted((SEG / camera / "train" / "images").glob("*.png")):
        rgb = np.array(Image.open(p).convert("RGB"))
        rc = sun_rc(camera, p.stem, rgb)
        if rc is None:
            continue
        mask = np.array(Image.open(SEG / camera / "train" / "masks" / p.name))
        mask = mask[..., 0] if mask.ndim == 3 else mask
        sky = (mask == LABEL_SKY) & (radius_map(camera) <= 29)
        d = np.rint(sun_dist(rc)).astype(int)
        sel = sky & (d <= D_MAX)
        if not sel.any():
            continue
        c = maps_for(rgb, np.zeros((64, 64), np.float32))["nrbr_cont_fuse"]
        g = gray(rgb)
        for dd, cv, gv in zip(d[sel], c[sel], g[sel]):
            cs[dd].append(cv)
            gs[dd].append(gv)
    cmed = np.array([np.median(v) if len(v) >= 30 else np.nan for v in cs])
    gmed = np.array([np.median(v) if len(v) >= 30 else np.nan for v in gs])
    idx = np.where(~np.isnan(cmed))[0]
    cmed = np.interp(np.arange(D_MAX + 1), idx, cmed[idx])
    gmed = np.interp(np.arange(D_MAX + 1), idx, gmed[idx])
    c_far = float(np.median(cmed[FAR[0]: FAR[1] + 1]))
    g_far = float(np.median(gmed[FAR[0]: FAR[1] + 1]))
    return {"c_ref": np.maximum(0.0, cmed - c_far), "g_ratio": np.clip(g_far / gmed, 0.2, 1.5),
            "c_med": cmed, "g_med": gmed, "n": [len(v) for v in cs]}


def sun_corrected(rgb, camera, rc, ref, prof) -> tuple[np.ndarray, np.ndarray]:
    """(c_sun, gray_sun): colour and position-corrected brightness after the sun correction."""
    c = maps_for(rgb, np.zeros((64, 64), np.float32))["nrbr_cont_fuse"].astype(np.float64)
    g = flat_gray(rgb, camera, prof)
    if rc is None:
        return c, g
    d = np.clip(sun_dist(rc), 0, D_MAX)
    c_ref = np.interp(d, np.arange(D_MAX + 1), ref["c_ref"])
    ratio = np.interp(d, np.arange(D_MAX + 1), ref["g_ratio"])
    c_sun = np.clip((c - c_ref) / np.maximum(1.0 - c_ref, 1e-6), 0.0, 1.0)
    return c_sun, np.clip(g * ratio, 0.0, 1.0)


def formula(c: np.ndarray, g: np.ndarray) -> np.ndarray:
    return (c + K * (1.0 - g) * np.minimum(1.0, c / C0)) / (1.0 + K)


def maps_all(rgb, prob, camera, rc, ref, prof) -> dict[str, np.ndarray]:
    c = maps_for(rgb, np.zeros((64, 64), np.float32))["nrbr_cont_fuse"].astype(np.float64)
    pos = formula(c, flat_gray(rgb, camera, prof))
    c_s, g_s = sun_corrected(rgb, camera, rc, ref, prof)
    sun = formula(c_s, g_s)
    f32 = lambda a: a.astype(np.float32)  # noqa: E731
    return {
        "nrbr_cont_fuse": c,
        "nrbr_cont_fuse_sun": c_s,
        "two_branch_pos": pos,
        "two_branch_pos_sun": sun,
        "seg_two_branch_pos": geometric_fuse(prob, f32(pos), ALPHA).astype(np.float64),
        "seg_two_branch_pos_sun": geometric_fuse(prob, f32(sun), ALPHA).astype(np.float64),
        "unet": prob.astype(np.float64),
    }


NAMES = {
    "nrbr_cont_fuse": "NRBR continuous, fuse mapping (old)",
    "nrbr_cont_fuse_sun": "NRBR continuous, fuse mapping + sun reference",
    "two_branch_pos": "NRBR two-branch, position-corrected",
    "two_branch_pos_sun": "NRBR two-branch, position-corrected + sun reference (new)",
    "seg_two_branch_pos": "Seg+NRBR two-branch, position-corrected",
    "seg_two_branch_pos_sun": "Seg+NRBR two-branch, position-corrected + sun reference (new)",
    "unet": "U-Net P(cloud)",
}


def main() -> None:
    cams = ("Skippd", "Riga")
    profs = {c: clear_sky_profile(c) for c in cams}
    refs = {c: build_reference(c) for c in cams}
    for c, r in refs.items():
        print(f"{c} clear sky vs distance from sun (d = 0, 2, 4, 6, 10, 15 px): c "
              + ", ".join(f"{r['c_med'][i]:.2f}" for i in (0, 2, 4, 6, 10, 15))
              + "   gray " + ", ".join(f"{r['g_med'][i]:.2f}" for i in (0, 2, 4, 6, 10, 15))
              + f"   (sky px at d<=6: {sum(r['n'][:7])})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    def prob_of(rgb):
        x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
        with torch.no_grad():
            return F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()

    # 1) GT pixels near / far from the sun, all test images
    vals = {zone: {m: {"sky": [], "cloud": []} for m in NAMES} for zone in ("near", "far")}
    cache, n_sun = {}, 0
    for cam in cams:
        rr = radius_map(cam)
        for p in sorted((SEG / cam / "test" / "images").glob("*.png")):
            rgb = np.array(Image.open(p).convert("RGB"))
            mask = np.array(Image.open(SEG / cam / "test" / "masks" / p.name))
            mask = three_class(mask[..., 0] if mask.ndim == 3 else mask)
            rc = sun_rc(cam, p.stem, rgb)
            prob = prob_of(rgb)
            mp = maps_all(rgb, prob, cam, rc, refs[cam], profs[cam])
            cache[(cam, p.stem)] = (gray(rgb), mp, rgb, rc)
            if rc is None:
                continue
            n_sun += 1
            inside = disk_for(mask, rr)
            d = sun_dist(rc)
            for zone, sel in (("near", inside & (d <= NEAR)), ("far", inside & (d > NEAR))):
                for m in NAMES:
                    vals[zone][m]["sky"].extend(mp[m][sel & (mask == LABEL_SKY)].tolist())
                    vals[zone][m]["cloud"].extend(mp[m][sel & (mask == LABEL_CLOUD)].tolist())

    rows, result = [], {"K": K, "C0": C0, "near_px": NEAR, "n_test_images_with_sun": n_sun,
                        "reference": {c: {k: np.asarray(v).tolist() for k, v in r.items()} for c, r in refs.items()}}
    print(f"\nGT pixels, {n_sun} test images with a known sun position")
    for zone in ("near", "far"):
        n_s, n_c = len(vals[zone]["unet"]["sky"]), len(vals[zone]["unet"]["cloud"])
        label = f"within {NEAR} px of the sun" if zone == "near" else f"more than {NEAR} px from the sun"
        print(f"\n{label}: {n_s} sky px, {n_c} cloud px")
        print(f"{'map':24s} {'sky mean':>9s} {'cloud mean':>11s} {'AUC':>6s}")
        result[zone] = {}
        for m in NAMES:
            s, c = np.array(vals[zone][m]["sky"]), np.array(vals[zone][m]["cloud"])
            e = {"sky_mean": float(s.mean()), "cloud_mean": float(c.mean()), "auc": auc(c, s)}
            result[zone][m] = e
            print(f"{m:24s} {e['sky_mean']:9.3f} {e['cloud_mean']:11.3f} {e['auc']:6.3f}")
            rows.append(["GT pixels", label, NAMES[m], f"{e['sky_mean']:.4f}", f"{e['cloud_mean']:.4f}",
                         f"{e['auc']:.4f}", n_s, n_c, "", "", ""])

    # 2) thickness pairs: nothing else should get worse
    def load(path):
        return [p for p in json.loads(path.read_text(encoding="utf-8"))["pairs"]
                if p["answer"] in ("A", "B", "same") and on_gt_cloud(p)]

    manual = load(PAIRS_MANUAL)
    test = [p for p in manual if split_of(p["camera"], p["stem"]) == "test"]
    script = load(PAIRS_SCRIPT)
    for p in manual + script:
        key = (p["camera"], p["stem"])
        if key not in cache:
            rgb = load_rgb(*key)
            rc = sun_rc(key[0], key[1], rgb)
            cache[key] = (gray(rgb), maps_all(rgb, prob_of(rgb), key[0], rc, refs[key[0]], profs[key[0]]), rgb, rc)
    maps = {k: (v[0], v[1]) for k, v in cache.items()}
    rng = np.random.default_rng(0)
    near_pairs = sum(1 for p in manual if cache[(p["camera"], p["stem"])][3] is not None and
                     min(sun_dist(cache[(p["camera"], p["stem"])][3])[tuple(p[k])] for k in ("a", "b")) <= NEAR)
    print(f"\nhand-placed pairs with a point within {NEAR} px of the sun: {near_pairs} of {len(manual)}")
    result["pairs_near_sun"] = near_pairs
    for name, subset in (("hand-placed, test half", test), ("script-placed", script)):
        r = evaluate(subset, maps, rng)
        result[name] = r
        print(f"\n{name} ({len(subset)} pairs): strict A/B agreement")
        for m in NAMES:
            e = r[m]
            print(f"  {m:24s} {e['strict']:6.1%} [{e['strict_ci95'][0]:.0%},{e['strict_ci95'][1]:.0%}]")
            rows.append(["thickness pairs", name, NAMES[m], "", "", "", "", "",
                         f"{100 * e['strict']:.1f}", f"{100 * e['strict_ci95'][0]:.1f}", f"{100 * e['strict_ci95'][1]:.1f}"])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sun_reference.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    with (OUT / "sun_reference_results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["test", "subset", "map", "gt_sky_mean", "gt_cloud_mean", "auc_cloud_vs_sky", "n_sky_px",
                    "n_cloud_px", "strict_agree_pct", "strict_ci95_lo", "strict_ci95_hi"])
        w.writerows(rows)
    figure(cache, refs)
    print(OUT)


def figure(cache: dict, refs: dict) -> None:
    keys = [k for k, v in cache.items() if v[3] is not None and 6 <= v[3][0] <= 57 and 6 <= v[3][1] <= 57]
    keys = keys[:: max(1, len(keys) // 6)][:6]
    fig, ax = plt.subplots(len(keys) + 1, 4, figsize=(9, 2.3 * (len(keys) + 1)))
    for cam, r in refs.items():
        ax[0, 0].plot(r["c_med"], label=f"{cam} c")
        ax[0, 1].plot(r["g_med"], label=f"{cam} gray")
    ax[0, 0].set_title("clear-sky c vs sun distance", fontsize=8)
    ax[0, 1].set_title("clear-sky gray vs sun distance", fontsize=8)
    for a in ax[0, :2]:
        a.legend(fontsize=6)
    for a in ax[0, 2:]:
        a.axis("off")
    for i, key in enumerate(keys, start=1):
        _, mp, rgb, rc = cache[key]
        inside = radius_map(key[0]) <= 29
        ax[i, 0].imshow(rgb)
        ax[i, 0].plot(rc[1], rc[0], "r+", ms=8)
        ax[i, 0].set_ylabel(f"{key[0]}\n{key[1][-12:]}", fontsize=7)
        for j, m in enumerate(("nrbr_cont_fuse", "two_branch_pos", "two_branch_pos_sun"), start=1):
            ax[i, j].imshow(np.where(inside, mp[m], np.nan), cmap="viridis", vmin=0, vmax=1)
            if i == 1:
                ax[i, j].set_title(m, fontsize=8)
        for a in ax[i]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle("Sun reference correction (red + = sun). Yellow = thick, dark = thin / sky.", fontsize=9)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    (OUT / "sun_reference_examples.png").write_bytes(buf.getvalue())
    plt.close(fig)


if __name__ == "__main__":
    main()
