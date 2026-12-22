"""Table of the Gaussian + Sobel edge agreement (from edge_agreement.py).

Writes table.md and table.csv next to edge_agreement.json.

  python paper/edge_table.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "output" / "paper_metrics" / "edge_agreement"
NAMES = {
    "nrbr_binary": "NRBR binary",
    "nrbr_cont_half": "NRBR continuous, (1-NRBR)/2",
    "nrbr_cont_fuse": "NRBR continuous, fuse mapping",
    "unet": "U-Net P(cloud)",
    "seg_nrbr_half": "Seg+NRBR, (1-NRBR)/2",
    "seg_nrbr_fuse": "Seg+NRBR, fuse mapping",
    "gray_photo": "Gray photo (ceiling)",
}


def main() -> None:
    data = json.loads((DIR / "edge_agreement.json").read_text(encoding="utf-8"))["summary"]
    sigmas = [str(s) for s in data["sigmas"]]
    ns = data["n_images_by_sigma"]
    margins = data["erode_px"]

    lines = [
        "Edge agreement inside clouds (Gaussian + Sobel). Cloud area shrunk by 2 + 2σ px; "
        "an image counts at a scale if at least 40 px are left. "
        "Mean over images, 95% bootstrap interval in brackets.",
        "",
        "Direction correlation (dir_corr, 0..1, higher = map edges match photo edges in place and direction):",
        "",
        "| Map | " + " | ".join(f"σ = {s} px (margin {margins[s]}, n = {ns[s]})" for s in sigmas) + " |",
        "|---|" + "---|" * len(sigmas),
    ]
    for key, label in NAMES.items():
        cells = []
        for s in sigmas:
            e = data["by_sigma"][s][key]
            cell = f"{e['dir_corr']:.3f} [{e['dir_ci95'][0]:.3f}, {e['dir_ci95'][1]:.3f}]"
            if key != "unet":
                cell += f" · {e['dir_better_than_unet']}/{ns[s]}"
            cells.append(cell)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "`k/n` = images where the map beats the U-Net. Wilcoxon p vs U-Net is in table.csv. "
        "Gray photo = the photo scored against itself: 1.000 by construction, the ceiling of this metric.",
        "",
        "Magnitude correlation (mag_corr, Pearson of edge strength, -1..1):",
        "",
        "| Map | " + " | ".join(f"σ = {s} px (n = {ns[s]})" for s in sigmas) + " |",
        "|---|" + "---|" * len(sigmas),
    ]
    for key, label in NAMES.items():
        cells = []
        for s in sigmas:
            e = data["by_sigma"][s][key]
            cells.append(f"{e['mag_corr']:.3f} [{e['mag_ci95'][0]:.3f}, {e['mag_ci95'][1]:.3f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    (DIR / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with (DIR / "table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["map", "sigma_px", "dir_corr", "dir_lo", "dir_hi", "mag_corr", "mag_lo", "mag_hi",
                    "better_than_unet", "n_images", "wilcoxon_p_vs_unet"])
        for s in sigmas:
            for key, label in NAMES.items():
                e = data["by_sigma"][s][key]
                w.writerow([label, s, f"{e['dir_corr']:.4f}", f"{e['dir_ci95'][0]:.4f}", f"{e['dir_ci95'][1]:.4f}",
                            f"{e['mag_corr']:.4f}", f"{e['mag_ci95'][0]:.4f}", f"{e['mag_ci95'][1]:.4f}",
                            e.get("dir_better_than_unet", ""), ns[s], e.get("dir_wilcoxon_p", "")])
    print((DIR / "table.md").read_text(encoding="utf-8"))
    print(DIR / "table.csv")


if __name__ == "__main__":
    main()
