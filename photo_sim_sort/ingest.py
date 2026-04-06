"""Discover images and extract sort keys (EXIF datetime or file mtime)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".heic"})


def _parse_exif_datetime(s: str) -> datetime | None:
    s = s.strip()[:19]
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _exif_datetime_from_image(img: Image.Image) -> datetime | None:
    exif = img.getexif()
    if exif:
        # DateTimeOriginal, DateTimeDigitized, DateTime (main IFD)
        for key in (36867, 36868, 306):
            raw = exif.get(key)
            if raw:
                dt = _parse_exif_datetime(str(raw))
                if dt is not None:
                    return dt
    try:
        sub = img.getexif().get_ifd(0x8769)
        for key in (36867, 36868):
            raw = sub.get(key)
            if raw:
                dt = _parse_exif_datetime(str(raw))
                if dt is not None:
                    return dt
    except (KeyError, TypeError, ValueError):
        pass
    return None


@dataclass
class ImageRecord:
    path: Path
    sort_key: datetime
    has_exif: bool


def discover_images(root: Path) -> list[Path]:
    root = root.resolve()
    paths: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
            paths.append(p)
    return sorted(paths, key=lambda x: str(x))


def load_records(paths: list[Path]) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    for path in paths:
        dt: datetime | None = None
        has_exif = False
        try:
            with Image.open(path) as img:
                dt = _exif_datetime_from_image(img)
                if dt is not None:
                    has_exif = True
        except OSError:
            pass
        if dt is None:
            try:
                st = path.stat()
                dt = datetime.fromtimestamp(st.st_mtime)
            except OSError:
                dt = datetime.fromtimestamp(0)
        records.append(ImageRecord(path=path, sort_key=dt, has_exif=has_exif))
    return records
