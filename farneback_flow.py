"""Farneback optical flow for seq U-Net inputs (same settings as CloudPred physics)."""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise SystemExit("OpenCV required for Farneback flow (pip install opencv-python)") from exc

from segment_nrbr import fisheye_mask

# Match Windanalysis_grid_lstm / TMP/optical_flow_methods.py
FLOW_PROC_RES = 256
FLOW_DUP_THRESH = 0.5
FARNEBACK_PARAMS = dict(
    pyr_scale=0.5,
    levels=5,
    winsize=51,
    iterations=5,
    poly_n=7,
    poly_sigma=1.5,
)
# Scale flow (pixels @ out_hw per step) so U-Net channels are ~O(1)
FLOW_INPUT_SCALE = 8.0


def farneback_flow_pair(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    *,
    out_hw: tuple[int, int] | None = None,
    proc: int = FLOW_PROC_RES,
) -> np.ndarray:
    """Dense Farneback flow rgb_a→rgb_b as (2, H, W) float32 in out-grid pixels/step.

    Computes at ``proc`` resolution (default 256), then resizes and rescales to
    ``out_hw`` (default: shape of ``rgb_a``). Zeros outside the fisheye disk.
    Near-duplicate frames return zeros.
    """
    if rgb_a.ndim != 3 or rgb_b.ndim != 3:
        raise ValueError("rgb frames must be HWC")
    h0, w0 = rgb_a.shape[:2]
    if out_hw is None:
        out_hw = (h0, w0)
    out_h, out_w = int(out_hw[0]), int(out_hw[1])

    def _gray256(rgb: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        return cv2.resize(g, (proc, proc), interpolation=cv2.INTER_AREA).astype(np.float32)

    a = _gray256(rgb_a)
    b = _gray256(rgb_b)
    if float(np.abs(a - b).mean()) < FLOW_DUP_THRESH:
        return np.zeros((2, out_h, out_w), dtype=np.float32)

    flow = cv2.calcOpticalFlowFarneback(
        a, b, None, flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN, **FARNEBACK_PARAMS
    )
    scale = out_w / float(proc)  # isotropic resize (square sky crops)
    vx = cv2.resize(flow[..., 0], (out_w, out_h), interpolation=cv2.INTER_AREA) * scale
    vy = cv2.resize(flow[..., 1], (out_w, out_h), interpolation=cv2.INTER_AREA) * scale
    out = np.stack([vx, vy], axis=0).astype(np.float32)

    disk = fisheye_mask((out_h, out_w))
    out[:, ~disk] = 0.0
    return out


def farneback_flows_for_frames(
    rgbs: list[np.ndarray],
    *,
    scale: float = FLOW_INPUT_SCALE,
) -> np.ndarray:
    """Pairwise Farneback for consecutive frames → (2*(T-1), H, W), scaled for U-Net."""
    if len(rgbs) < 2:
        raise ValueError("need at least 2 frames for flow")
    parts: list[np.ndarray] = []
    for a, b in zip(rgbs[:-1], rgbs[1:]):
        flow = farneback_flow_pair(a, b)
        parts.append(flow / float(scale))
    return np.concatenate(parts, axis=0)
