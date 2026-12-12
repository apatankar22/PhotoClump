"""Find visual paths and color themes in a photo collection."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from photo_sim_sort.ingest import ImageRecord

PALETTES = [
    ("Red", "#d3484e", 0),
    ("Orange", "#df803c", 24),
    ("Yellow", "#edc84e", 52),
    ("Green", "#54a563", 120),
    ("Cyan", "#38aeb1", 178),
    ("Blue", "#5881da", 226),
    ("Purple", "#985fc0", 275),
    ("Pink", "#dc78ab", 325),
]


def visual_trail(
    records: list[ImageRecord], embeddings: np.ndarray, labels: np.ndarray
) -> list[int]:
    """Walk to the nearest unused scene, starting with the earliest photo."""
    if not records:
        return []
    chronological = sorted(range(len(records)), key=lambda i: records[i].sort_key)
    representatives = {}
    for i in chronological:
        key = ("scene", int(labels[i])) if labels[i] >= 0 else ("photo", i)
        representatives.setdefault(key, i)

    candidates = np.array(list(representatives.values()))
    vectors = embeddings[candidates]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)
    current = 0
    steps = [int(candidates[current])]
    available = np.ones(len(candidates), dtype=bool)
    available[current] = False
    while len(steps) < min(8, len(candidates)):
        scores = np.where(available, vectors @ vectors[current], -np.inf)
        current = int(scores.argmax())
        available[current] = False
        steps.append(int(candidates[current]))
    return steps


def palette_matches(records: list[ImageRecord]) -> dict[str, list[int]]:
    """Rank photos by visible area in each saturated color family."""
    matches: dict[str, list[tuple[float, int]]] = {name: [] for name, _, _ in PALETTES}
    centers = np.array([hue for _, _, hue in PALETTES])
    for i, record in enumerate(records):
        try:
            with Image.open(record.path) as source:
                photo = ImageOps.exif_transpose(source).convert("RGBA")
                photo.thumbnail((64, 64))
                visible = np.asarray(photo)[..., 3] >= 128
                hsv = np.asarray(photo.convert("HSV"))[visible]
        except OSError:
            continue
        if not len(hsv):
            continue
        colorful = hsv[(hsv[:, 1] >= 64) & (hsv[:, 2] >= 48)]
        hues = colorful[:, 0].astype(float) * (360 / 256)
        distances = np.abs(hues[:, None] - centers)
        nearest = np.minimum(distances, 360 - distances).argmin(axis=1)
        coverage = np.bincount(nearest, minlength=len(PALETTES)) / len(hsv)
        for (name, _, _), share in zip(PALETTES, coverage):
            if share >= 0.08:
                matches[name].append((float(share), i))

    return {
        name: [i for _, i in sorted(scores, key=lambda match: (-match[0], match[1]))[:6]]
        for name, scores in matches.items()
        if scores
    }
