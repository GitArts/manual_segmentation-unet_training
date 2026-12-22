"""Two summary tables on ALL 430 hand-placed pairs (no split), plus K graphs.

Table 1: the six original maps.
Table 2: the SAME six maps, each with two-branch + position correction:

    t = (m + K * (1 - gray_flat) * gate) / (1 + K)

  m          the map's own value (NRBR binary, NRBR (1-NRBR)/2, NRBR fuse,
             U-Net P(cloud))
  gray_flat  photo brightness, position-corrected (two_branch_pos.flat_gray)
  gate       min(1, c / C0): the absolute blue / grey test from NRBR
             (c = NRBR fuse value, C0 = 0.1); blue sky / haze gets no
             darkness bonus
  Seg+NRBR versions: P(cloud)^0.7 * t^0.3 with t built from that NRBR map.
K = 0 gives back the original map, so table 1 = K = 0.

For every map, K (0.00 .. 3.00, step 0.05) and d (0.000 .. 0.300, step
0.005) are chosen on all 430 pairs: highest agreement WITH "same"
(K ties: higher agreement without "same", then smaller K; d ties: smaller d). Scores 1 or 0, no half points.

Output: output/transparency_pairs/summary/
  summary_tables_all_pairs_best_K.csv   the two tables
  k_sweep.csv, k_sweep.png               scores against K (best d at each K)

  python paper/summary_tables_best_k.py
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
from dark_point_features import load_rgb  # noqa: E402
from edge_agreement import gray  # noqa: E402
from eval_transparency_pairs import on_gt_cloud  # noqa: E402
from fuse_unet_nrbr import geometric_fuse  # noqa: E402
from pick_pairs import OUT as PAIRS_MANUAL  # noqa: E402
from segment_nrbr import LABEL_CLOUD  # noqa: E402
from three_class_all import GRID, said  # noqa: E402
from two_branch import ALPHA, C0, MIN_GAP  # noqa: E402
from two_branch_pos import clear_sky_profile, flat_gray, radius_map  # noqa: E402
from unet_model import UNet64  # noqa: E402

OUT = ROOT / "output" / "transparency_pairs" / "summary"
K_GRID = np.round(np.arange(0.0, 3.0001, 0.05), 2)
# map key: (label, base map used for the two-branch, fused with U-Net?)
MAPS = {
    "nrbr_binary": ("NRBR binary", "nrbr_binary", False),
    "nrbr_cont_half": ("NRBR continuous, (1-NRBR)/2", "nrbr_cont_half", False),
    "nrbr_cont_fuse": ("NRBR continuous, fuse mapping", "nrbr_cont_fuse", False),
    "unet": ("U-Net P(cloud)", "unet", False),
    "seg_nrbr_half": ("Seg+NRBR, (1-NRBR)/2", "nrbr_cont_half", True),
    "seg_nrbr_fuse": ("Seg+NRBR, fuse mapping", "nrbr_cont_fuse", True),
}


def build(base, flat, gate, prob, k, seg):
    t = (base + k * (1.0 - flat) * gate) / (1.0 + k)
    return geometric_fuse(prob, t.astype(np.float32), ALPHA).astype(np.float64) if seg else t


def main() -> None:
    profs = {cam: clear_sky_profile(cam) for cam in CENTERS}
    pairs = [p for p in json.loads(PAIRS_MANUAL.read_text(encoding="utf-8"))["pairs"]
             if p["answer"] in ("A", "B", "same") and on_gt_cloud(p)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = UNet64(in_channels=3, num_classes=int(state.get("num_classes", 3)), base=int(state.get("base_ch", 32))).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    img = {}
    for p in pairs:
        key = (p["camera"], p["stem"])
        if key in img:
            continue
        rgb = load_rgb(*key)
        x = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).to(device)
        with torch.no_grad():
            prob = F.softmax(model(x), dim=1)[0, LABEL_CLOUD].cpu().numpy()
        m = {k: v.astype(np.float64) for k, v in maps_for(rgb, prob).items()}
        m["gray"], m["flat"], m["prob"] = gray(rgb), flat_gray(rgb, key[0], profs[key[0]]), prob.astype(np.float64)
        m["gate"] = np.minimum(1.0, m["nrbr_cont_fuse"] / C0)
        img[key] = m

    def at(name):
        return tuple(np.array([img[(p["camera"], p["stem"])][name][tuple(p[w])] for p in pairs]) for w in ("a", "b"))

    pt = {n: at(n) for n in (*MAPS, "nrbr_cont_half", "gray", "flat", "prob", "gate")}
    ans = np.array([p["answer"] for p in pairs])
    ab = ans != "same"
    g = pt["gray"][0] - pt["gray"][1]
    bright = np.where(g >= MIN_GAP, 1, np.where(g <= -MIN_GAP, -1, 0))
    darker_thicker = ab & (bright != 0) & (((ans == "A") & (bright == -1)) | ((ans == "B") & (bright == 1)))
    brighter_thicker = ab & (bright != 0) & ~darker_thicker
    differ = ab & (bright != 0)

    def values(name, k):
        _, base, seg = MAPS[name]
        if k == 0 and not seg:
            return pt[name]
        if k == 0:
            return pt[name]  # original Seg+NRBR map
        return tuple(build(pt[base][i], pt["flat"][i], pt["gate"][i], pt["prob"][i], k, seg) for i in (0, 1))

    def stats(va, vb, d):
        s = said(va - vb, d)
        ok = s == ans
        a_lower, b_lower = s == "B", s == "A"
        return {
            "with_same": ok.mean(), "without_same": ok[ab].mean(), "same_correct": ok[~ab].mean(),
            "says_same": (s == "same").mean(), "darker_thicker": ok[darker_thicker].mean(),
            "brighter_thicker": ok[brighter_thicker].mean(),
            "calls_darker_thinner": ((((bright == -1) & a_lower) | ((bright == 1) & b_lower))[differ]).mean(),
            "calls_brighter_thinner": ((((bright == 1) & a_lower) | ((bright == -1) & b_lower))[differ]).mean(),
        }

    def best_d(va, vb):
        sc = [(said(va - vb, d) == ans).mean() for d in GRID]
        return float(GRID[int(np.argmax(sc))])

    # sweep K (best d at each K)
    sweep = {}
    for name in MAPS:
        sweep[name] = []
        for k in K_GRID:
            va, vb = values(name, float(k))
            d = best_d(va, vb)
            sweep[name].append({"K": float(k), "d": d, **stats(va, vb, d)})
    best_k = {n: max(sweep[n], key=lambda r: (round(r["with_same"], 9), round(r["without_same"], 9), -r["K"]))["K"]
              for n in MAPS}

    def full_map(name, key, k):
        m = img[key]
        _, base, seg = MAPS[name]
        return m[name] if k == 0 else build(m[base], m["flat"], m["gate"], m["prob"], k, seg)

    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731

    def row(name, k, label):
        va, vb = values(name, k)
        d = best_d(va, vb)
        s = stats(va, vb, d)
        # possible (theoretical) range: every map is built to lie in [0, 1]; plain binary has only 0 and 1
        vrange = "0 or 1 (two values)" if (name == "nrbr_binary" and k == 0) else "0 to 1"
        return [label, "" if k == 0 else f"{k:.2f}", vrange, f"{d:.3f}",
                pct(s["without_same"]), pct(s["with_same"]), pct(s["darker_thicker"]), pct(s["brighter_thicker"]),
                pct(s["calls_darker_thinner"]), pct(s["calls_brighter_thinner"])]

    rows1 = [row(n, 0.0, lab) for n, (lab, _, _) in MAPS.items()]
    rows2 = [row(n, best_k[n], f"{lab} + two-branch + position correction") for n, (lab, _, _) in MAPS.items()]

    head = ["algorithm", "K (best on all pairs)", "possible value range", "d (best on all pairs)",
            f"agreement without 'same' ({ab.sum()} A/B pairs) %", f"agreement with 'same' ({len(pairs)} pairs) %",
            f"you: darker point thicker ({darker_thicker.sum()} pairs) agreement %",
            f"you: brighter point thicker ({brighter_thicker.sum()} pairs) agreement %",
            f"calls darker point thinner ({differ.sum()} pairs) %",
            f"calls brighter point thinner ({differ.sum()} pairs) %"]
    you = ["You (annotator)", "", "", "", "", "", "", "",
           pct(brighter_thicker.sum() / differ.sum()), pct(darker_thicker.sum() / differ.sum())]
    note = (f"All hand-placed pairs (both points on GT cloud), both cameras, {len(pairs)} pairs "
            f"(A {(ans == 'A').sum()}, B {(ans == 'B').sum()}, same {(ans == 'same').sum()}). No split: K and d "
            f"chosen on these same pairs (best agreement with 'same'). Scores 1 or 0, no half points.")
    with (OUT / "summary_tables_all_pairs_best_K.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        for i, (title, rows) in enumerate((("Table 1. Before two-branch and position correction", rows1),
                                          ("Table 2. With two-branch and position correction", rows2))):
            if i:
                w.writerow([])
            w.writerow([f"{title}. {note}"])
            w.writerow(head)
            w.writerow(you)
            w.writerows(rows)
            print(f"\n{title}")
            for r in rows:
                print("  " + " | ".join(r))

    keys = ["K", "d", "with_same", "without_same", "same_correct", "says_same", "darker_thicker", "brighter_thicker",
            "calls_darker_thinner", "calls_brighter_thinner"]
    with (OUT / "k_sweep.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["map", *keys])
        for name, (lab, _, _) in MAPS.items():
            for r in sweep[name]:
                w.writerow([lab, r["K"], r["d"], *(pct(r[k]) for k in keys[2:])])

    panels = (("with_same", "Agreement with \"same\" (430 pairs)"),
              ("without_same", "Agreement without \"same\" (363 A/B pairs)"),
              ("darker_thicker", f"You: darker point thicker ({darker_thicker.sum()} pairs)"),
              ("brighter_thicker", f"You: brighter point thicker ({brighter_thicker.sum()} pairs)"),
              ("same_correct", "Correct when you said \"same\" (67 pairs)"),
              ("d", "Best d at each K"))
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    cmap = plt.get_cmap("tab10")
    for (key, title), a in zip(panels, ax.ravel()):
        for i, (name, (lab, _, _)) in enumerate(MAPS.items()):
            y = np.array([r[key] for r in sweep[name]]) * (1 if key == "d" else 100)
            a.plot(K_GRID, y, color=cmap(i), lw=1.8, label=lab)
            j = int(np.argmin(np.abs(K_GRID - best_k[name])))
            a.plot(K_GRID[j], y[j], "o", color=cmap(i), ms=7)
        a.set_title(title, fontsize=10)
        a.set_xlabel("K (weight of the darkness branch; K = 0 = original map)")
        a.set_ylabel("d" if key == "d" else "%")
        if key != "d":
            a.axhline(100 * {"darker_thicker": 0, "brighter_thicker": 0}.get(key, 0), color="none")
            a.set_ylim(0, 101)
        a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Effect of K (two-branch + position correction), all 430 hand-placed pairs. "
                 "At each K the best d is used. Dots: chosen K.", fontsize=11)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    (OUT / "k_sweep.png").write_bytes(buf.getvalue())
    plt.close(fig)
    print("\nbest K:", best_k)
    print(OUT)


if __name__ == "__main__":
    main()
