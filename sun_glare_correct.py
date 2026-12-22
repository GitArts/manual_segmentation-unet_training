"""Correct NRBR cloud-likeness near a clouded sun (glare bias).

Uses azimuth/zenith sun position, luminance clouded/clean gate, then replaces
glare-biased ``c`` near the sun with an annulus mean, faded radially.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from lib.sun_position_identification import sun_position
from segment_nrbr import (
    SUN_DISK_RADIUS,
    fisheye_mask,
    load_sun_lum_threshold,
    luminance_map,
)
from skippd_io import datetime_from_filename

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "output" / "dataset_seq"
DEFAULT_R0 = float(SUN_DISK_RADIUS)  # core / glare radius
DEFAULT_R1 = 10.0
DEFAULT_P_CLOUD_FLOOR = 0.2
DEFAULT_MIN_ANNULUS = 8


_FRAME_RE = re.compile(r"^t_(\d+)$", re.IGNORECASE)


def load_folder_times(dataset_dir: Path | None = None) -> dict[str, list[datetime]]:
    """folder -> capture times from approved_manifest.json (or source filenames)."""
    dataset_dir = dataset_dir or DEFAULT_DATASET
    path = dataset_dir / "approved_manifest.json"
    out: dict[str, list[datetime]] = {}
    if not path.is_file():
        return out
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return out
    if not isinstance(data, list):
        return out
    for entry in data:
        folder = entry.get("folder")
        if not folder:
            continue
        times: list[datetime] = []
        for s in entry.get("times") or []:
            try:
                times.append(datetime.fromisoformat(str(s)))
            except ValueError:
                continue
        if not times:
            for src in entry.get("sources") or []:
                try:
                    times.append(datetime_from_filename(Path(src).name))
                except ValueError:
                    continue
        if times:
            out[str(folder)] = times
    return out


def resolve_time(
    path: Path,
    *,
    folder_times: dict[str, list[datetime]] | None = None,
    images_root: Path | None = None,
) -> datetime | None:
    """Resolve capture time for a curated ``seq_*/t_*.png`` or JPEG filename."""
    images_root = images_root or (DEFAULT_DATASET / "images")
    folder_times = folder_times if folder_times is not None else load_folder_times()

    try:
        rel = path.resolve().relative_to(images_root.resolve())
    except ValueError:
        try:
            return datetime_from_filename(path.name)
        except ValueError:
            return None

    parts = rel.parts
    if len(parts) < 2:
        return None
    folder, stem = parts[0], Path(parts[-1]).stem
    m = _FRAME_RE.match(stem)
    if not m:
        return None
    frame_idx = int(m.group(1))
    times = folder_times.get(folder)
    if times and 0 <= frame_idx < len(times):
        return times[frame_idx]
    return None


def sun_xy(time: datetime) -> tuple[int, int]:
    """Sun center (row, col) from solar azimuth/zenith."""
    sun_row, sun_col, _ = sun_position(time)
    return int(sun_row), int(sun_col)


def is_sun_clouded(
    rgb: np.ndarray,
    sun_row: int,
    sun_col: int,
    *,
    sun_lum_threshold: float | None = None,
    sun_radius: float = DEFAULT_R0,
) -> bool:
    """True if mean luminance on the sun disk is below the clean/clouded threshold."""
    if sun_lum_threshold is None:
        sun_lum_threshold = load_sun_lum_threshold()
    h, w = rgb.shape[:2]
    rows = np.arange(h)[:, None]
    cols = np.arange(w)[None, :]
    disk = fisheye_mask((h, w))
    sun_disk = (rows - sun_row) ** 2 + (cols - sun_col) ** 2 <= float(sun_radius) ** 2
    on_sun = disk & sun_disk
    if not np.any(on_sun):
        return False
    lum = luminance_map(rgb)
    return float(lum[on_sun].mean()) < float(sun_lum_threshold)


def radial_weight(
    shape: tuple[int, int],
    sun_row: int,
    sun_col: int,
    *,
    r0: float = DEFAULT_R0,
    r1: float = DEFAULT_R1,
    smooth: bool = False,
) -> np.ndarray:
    """Sun correction weight.

    Default (``smooth=False``): hard disk ``w=1`` for ``r<=r0``, else ``0``.
    If ``smooth=True``: ``w=1`` for ``r<=r0``, cosine fade to ``0`` at ``r1``.
    """
    r0 = float(r0)
    h, w = shape
    rows = np.arange(h, dtype=np.float32)[:, None]
    cols = np.arange(w, dtype=np.float32)[None, :]
    dist = np.sqrt((rows - sun_row) ** 2 + (cols - sun_col) ** 2)
    wgt = np.zeros(shape, dtype=np.float32)
    wgt[dist <= r0] = 1.0
    if smooth:
        r1 = float(max(r1, r0 + 1e-3))
        ring = (dist > r0) & (dist < r1)
        t = (dist[ring] - r0) / (r1 - r0)
        wgt[ring] = 0.5 * (1.0 + np.cos(np.pi * t)).astype(np.float32)
    return wgt


def correct_cloud_likeness(
    c: np.ndarray,
    p_cloud: np.ndarray,
    sun_row: int,
    sun_col: int,
    clouded: bool,
    *,
    valid: np.ndarray | None = None,
    r0: float = DEFAULT_R0,
    r1: float = DEFAULT_R1,
    p_cloud_floor: float = DEFAULT_P_CLOUD_FLOOR,
    min_annulus: int = DEFAULT_MIN_ANNULUS,
    smooth: bool = False,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Ring-mean replace of ``c`` near clouded sun (hard disk by default).

    Returns ``(c_corrected, weight, c_ref_or_None)``.
    Sky / low ``p_cloud`` pixels are left unchanged. Clean sun → no change.
    """
    c = np.asarray(c, dtype=np.float32)
    p_cloud = np.asarray(p_cloud, dtype=np.float32)
    out = c.copy()
    shape = out.shape
    if valid is None:
        valid = fisheye_mask(shape)
    else:
        valid = np.asarray(valid, dtype=bool)

    w = radial_weight(shape, sun_row, sun_col, r0=r0, r1=r1, smooth=smooth)
    w = np.where(valid, w, 0.0).astype(np.float32)

    if not clouded:
        return out, w, None

    h, ww = shape
    rows = np.arange(h, dtype=np.float32)[:, None]
    cols = np.arange(ww, dtype=np.float32)[None, :]
    dist = np.sqrt((rows - sun_row) ** 2 + (cols - sun_col) ** 2)
    cloud_px = valid & (p_cloud >= float(p_cloud_floor))

    annulus = cloud_px & (dist > float(r0)) & (dist <= float(r1))
    if int(annulus.sum()) < int(min_annulus):
        annulus = cloud_px & (dist > float(r0))
    if int(annulus.sum()) < int(min_annulus):
        annulus = cloud_px

    if not np.any(annulus):
        return out, w, None

    c_ref = float(np.mean(c[annulus]))
    apply = cloud_px & (w > 0)
    out[apply] = ((1.0 - w[apply]) * c[apply] + w[apply] * c_ref).astype(np.float32)
    out[~valid] = 0.0
    return out, w, c_ref
