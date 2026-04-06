"""DBSCAN on cosine distance; expand noise points into singleton clusters."""

from __future__ import annotations

from datetime import datetime

import numpy as np
from sklearn.cluster import DBSCAN

from photo_sim_sort.ingest import ImageRecord


def cluster_embeddings(
    embeddings: np.ndarray, eps: float, min_samples: int
) -> np.ndarray:
    if len(embeddings) == 0:
        return np.array([], dtype=np.int64)
    clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
    return clustering.fit_predict(embeddings).astype(np.int64)


def expand_noise_to_singletons(labels: np.ndarray) -> np.ndarray:
    """Replace DBSCAN noise label -1 with unique cluster ids."""
    labels = labels.copy()
    valid = labels[labels >= 0]
    next_id = int(valid.max()) + 1 if valid.size else 0
    noise_idx = np.where(labels < 0)[0]
    for i in noise_idx:
        labels[i] = next_id
        next_id += 1
    return labels


def renumber_clusters_by_earliest_time(
    labels: np.ndarray, records: list[ImageRecord]
) -> np.ndarray:
    """Map arbitrary cluster ids to 0..K-1 sorted by earliest sort_key in cluster."""
    if len(labels) == 0:
        return labels
    unique = sorted(set(labels.tolist()))
    earliest: list[tuple[datetime, int]] = []
    for cid in unique:
        members = [i for i, lb in enumerate(labels) if lb == cid]
        e = min(records[i].sort_key for i in members)
        earliest.append((e, cid))
    earliest.sort(key=lambda x: (x[0], x[1]))
    old_to_new = {old: new for new, (_, old) in enumerate(earliest)}
    return np.array([old_to_new[lb] for lb in labels], dtype=np.int64)
