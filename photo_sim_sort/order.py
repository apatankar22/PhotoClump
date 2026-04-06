"""Order images within a cluster: EXIF time when any member has EXIF; else greedy NN."""

from __future__ import annotations

import numpy as np

from photo_sim_sort.ingest import ImageRecord


def order_cluster_indices(
    member_indices: list[int],
    records: list[ImageRecord],
    embeddings: np.ndarray,
) -> list[int]:
    if not member_indices:
        return []
    idx_list = list(member_indices)
    any_exif = any(records[i].has_exif for i in idx_list)
    if any_exif:
        idx_list.sort(key=lambda i: (records[i].sort_key, str(records[i].path)))
        return idx_list
    local = list(range(len(idx_list)))
    emb = np.asarray(
        [embeddings[idx_list[j]] for j in local], dtype=np.float32
    )
    start_local = min(
        local,
        key=lambda j: (records[idx_list[j]].sort_key, str(records[idx_list[j]].path)),
    )
    ordered_local: list[int] = [start_local]
    remaining = set(local) - {start_local}
    current = start_local
    while remaining:
        cur = emb[current]
        best_j: int | None = None
        best_sim = -2.0
        for j in remaining:
            sim = float(np.dot(cur, emb[j]))
            if sim > best_sim:
                best_sim = sim
                best_j = j
        assert best_j is not None
        ordered_local.append(best_j)
        remaining.remove(best_j)
        current = best_j
    return [idx_list[j] for j in ordered_local]
