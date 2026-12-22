"""Structure (edge) table for the six original maps only, with the parameters
that build each map. No two-branch, no position correction, no pair scoring.

Scores are taken from table 1 of edge_tables_sync.py (run that first):
direction correlation of the map's edges with the photo's edges inside GT
cloud (GT cloud shrunk by 2 + 2*sigma px). sigma 0 = Sobel only, no blur.

Output (new file): output/paper_metrics/edge_agreement_sync/edge_map_only.csv

  python paper/edge_map_only_table.py
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "output" / "paper_metrics" / "edge_agreement_sync" / "edge_tables.csv"
OUT = SRC.with_name("edge_map_only.csv")

PARAMS = {
    "NRBR binary": "NRBR = (B-R)/(B+R); cloud = 1 if NRBR < 0.10, else 0",
    "NRBR continuous, (1-NRBR)/2": "NRBR = (B-R)/(B+R); value = (1 - NRBR) / 2",
    "NRBR continuous, fuse mapping": "NRBR = (B-R)/(B+R); value = clip((0.10 - NRBR) / 0.40, 0, 1)",
    "U-Net P(cloud)": "trained U-Net (64x64 RGB input); value = softmax P(cloud)",
    "Seg+NRBR, (1-NRBR)/2": "P(cloud)^0.7 * ((1 - NRBR) / 2)^0.3  (alpha = 0.7)",
    "Seg+NRBR, fuse mapping": "P(cloud)^0.7 * clip((0.10 - NRBR) / 0.40, 0, 1)^0.3  (alpha = 0.7)",
    "Grey photo (ceiling)": "0.299 R + 0.587 G + 0.114 B (the photo itself)",
}


def main() -> None:
    rows = list(csv.reader(SRC.open(encoding="utf-8-sig")))
    head = rows[1]
    end = rows.index([]) if [] in rows else len(rows)
    table1 = rows[2:end]
    sig = [i for i, h in enumerate(head) if h.startswith("sigma") and "CI" not in h]
    labels = ["Sobel only (no blur)" + head[sig[0]][len("sigma 0 px"):]] + \
             [f"Gaussian + Sobel, {head[i]}" for i in sig[1:]]
    with OUT.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["Structure (edge) agreement of the original maps inside GT cloud. Direction correlation of the "
                    "map's edges with the photo's edges; 1 = same edges as the photo. GT cloud shrunk by "
                    "2 + 2*sigma px."])
        w.writerow(["algorithm", "map parameters", "possible value range", *labels, "sigma 1 px 95% CI"])
        for r in table1:
            w.writerow([r[0], PARAMS[r[0]], r[2], *(r[i] for i in sig), r[-1]])
            print(" | ".join([r[0], *(r[i] for i in sig)]))
    print(OUT)


if __name__ == "__main__":
    main()
