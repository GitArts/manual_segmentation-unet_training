"""Riga sky-camera helpers for 64×64 review (same crop/disk/sun as the preview viewer)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from math import asin, atan2, cos, degrees, radians, sin, tan
from pathlib import Path

import numpy as np
from PIL import Image

INFER_SIZE = 64
DISPLAY_SIZE = 640
DISK_RADIUS_FRAC = 0.47
RIGA_LAT = 56.95
RIGA_LON = 24.11
CAM_IMAGE_UP_AZIMUTH = 152.0
CAM_ORTHO_K = 0.956
CAM_AZIMUTH_LAG_DEG = 2.5


def crop_center_square(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return rgb[y0 : y0 + side, x0 : x0 + side]


def centered_disk(shape: tuple[int, int], frac: float = DISK_RADIUS_FRAC) -> np.ndarray:
    h, w = shape
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    r = frac * min(h, w)
    return (ys - cy) ** 2 + (xs - cx) ** 2 <= r * r


def solar_az_zen_riga(dt: datetime) -> tuple[float, float]:
    utc = dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    doy = utc.timetuple().tm_yday
    decl = radians(23.44 * sin(radians((360.0 / 365.25) * (doy - 80))))
    utc_hours = utc.hour + utc.minute / 60.0 + utc.second / 3600.0
    ha = radians(15.0 * (utc_hours + RIGA_LON / 15.0 - 12.0))
    lat = radians(RIGA_LAT)
    sin_el = sin(lat) * sin(decl) + cos(lat) * cos(decl) * cos(ha)
    el = asin(max(-1.0, min(1.0, sin_el)))
    zenith = 90.0 - degrees(el)
    az = degrees(atan2(sin(ha), cos(ha) * sin(lat) - tan(decl) * cos(lat)))
    azimuth = (az + 180.0) % 360.0
    return float(azimuth), float(zenith)


def sun_rc_riga_64(dt: datetime) -> tuple[int, int]:
    azimuth, zenith = solar_az_zen_riga(dt)
    side = INFER_SIZE
    cy = (side - 1) / 2.0
    cx = (side - 1) / 2.0
    rho = CAM_ORTHO_K * DISK_RADIUS_FRAC * side * sin(radians(zenith))
    theta = azimuth - CAM_AZIMUTH_LAG_DEG - CAM_IMAGE_UP_AZIMUTH
    x = cx - rho * sin(radians(theta))
    y = cy - rho * cos(radians(theta))
    return int(round(y)), int(round(x))


def load_riga_preview_64(path: Path) -> np.ndarray:
    small, _ = load_riga_preview_pair(path)
    return small


def load_riga_preview_pair(
    path: Path,
    display_size: int = DISPLAY_SIZE,
    display_gain: float = 1.22,
) -> tuple[np.ndarray, np.ndarray]:
    """64×64 for the model, larger brightened crop for the review UI."""
    rgb = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
    crop = crop_center_square(rgb)
    small = np.array(
        Image.fromarray(crop).resize((INFER_SIZE, INFER_SIZE), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    disk64 = centered_disk((INFER_SIZE, INFER_SIZE))
    small = small.copy()
    small[~disk64] = 0
    disp = np.array(
        Image.fromarray(crop).resize((display_size, display_size), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    disk_d = centered_disk((display_size, display_size))
    disp = disp.copy()
    disp[~disk_d] = 0
    if display_gain != 1.0:
        disp = np.clip(disp.astype(np.float32) * display_gain, 0, 255).astype(np.uint8)
        disp[~disk_d] = 0
    return small, disp


def _stem_from_preview_name(name: str) -> str:
    lower = name.lower()
    for suffix in ("_preview.jpg", "_preview.jpeg", "_preview.png"):
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def _in_window(dt: datetime, start_hour: int, end_hour: int) -> bool:
    minutes = dt.hour * 60 + dt.minute + dt.second / 60.0
    return start_hour * 60 <= minutes <= end_hour * 60


def list_riga_day_frames(
    data_dir: Path,
    day: str,
    *,
    start_hour: int = 6,
    end_hour: int = 21,
) -> list[tuple[Path, datetime]]:
    preview_dir = None
    for name in ("Preview", "preview"):
        p = data_dir / name / day
        if p.is_dir():
            preview_dir = p
            break
    if preview_dir is None:
        raise FileNotFoundError(f"No Preview/{day} under {data_dir}")
    meta_dir = data_dir / "metadata" / day
    images = sorted(
        p
        for p in preview_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    out: list[tuple[Path, datetime]] = []
    for img_path in images:
        stem = _stem_from_preview_name(img_path.name)
        meta_path = meta_dir / f"{stem}.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            dt = datetime.fromisoformat(str(meta.get("captured_at")))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
        if _in_window(dt, start_hour, end_hour):
            out.append((img_path, dt))
    out.sort(key=lambda x: x[1])
    return out


def list_riga_days(data_dir: Path) -> list[str]:
    for name in ("Preview", "preview"):
        root = data_dir / name
        if not root.is_dir():
            continue
        days = sorted(
            d.name
            for d in root.iterdir()
            if d.is_dir() and len(d.name) >= 10 and d.name[0:4].isdigit()
        )
        if days:
            return days
    return []
