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
    vectors = _unit_vectors(embeddings[candidates])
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


def diverse_shortlist(embeddings: np.ndarray) -> list[tuple[int, int]]:
    """Select up to six diverse photos and count the neighbors each represents."""
    if not len(embeddings):
        return []
    vectors = _unit_vectors(embeddings)
    first = int((vectors @ vectors.mean(axis=0)).argmax())
    chosen = [first]
    best_similarity = vectors @ vectors[first]
    best_similarity[first] = np.inf
    while len(chosen) < min(6, len(vectors)):
        next_photo = int(best_similarity.argmin())
        if best_similarity[next_photo] >= 0.90:
            break
        chosen.append(next_photo)
        best_similarity = np.maximum(best_similarity, vectors @ vectors[next_photo])
        best_similarity[chosen] = np.inf
    assignment = (vectors @ vectors[chosen].T).argmax(axis=1)
    assignment[chosen] = np.arange(len(chosen))
    counts = np.bincount(assignment, minlength=len(chosen))
    return [(photo, int(counts[i])) for i, photo in enumerate(chosen)]


def match_questions(
    embeddings: np.ndarray, echoes: list[tuple[int, int]]
) -> list[tuple[int, list[int], int]]:
    """Turn clear cross-date lookalikes into three-option questions."""
    vectors = _unit_vectors(embeddings)
    questions = []
    for anchor, answer in echoes:
        similarity = vectors @ vectors[anchor]
        other = vectors @ vectors[answer]
        eligible = np.flatnonzero(
            (similarity < similarity[answer] - 0.04) & (other < 0.95)
        )
        eligible = eligible[(eligible != anchor) & (eligible != answer)]
        if len(eligible) < 2:
            continue
        distractors = eligible[np.argsort(-similarity[eligible], kind="stable")[:2]]
        # Rotate the answer through the three positions across successive rounds.
        options = [int(i) for i in distractors]
        options.insert(len(questions) % 3, answer)
        questions.append((anchor, options, answer))
        if len(questions) == 5:
            break
    return questions


def _unit_vectors(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)
