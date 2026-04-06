"""Unit tests for intra-cluster ordering."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from photo_sim_sort.ingest import ImageRecord
from photo_sim_sort.order import order_cluster_indices


def test_order_cluster_greedy_nearest_neighbor_chain():
    base = datetime(2020, 1, 1)
    records = [
        ImageRecord(Path("/a/x.png"), base, False),
        ImageRecord(Path("/a/y.png"), base, False),
        ImageRecord(Path("/a/z.png"), base, False),
    ]
    v0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([0.99, 0.1414, 0.0], dtype=np.float32)
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    emb = np.stack([v0, v1, v2], axis=0)
    order = order_cluster_indices([0, 1, 2], records, emb)
    assert order[0] == 0
    assert set(order) == {0, 1, 2}
    assert order[1] == 1
    assert order[2] == 2


def test_order_cluster_prefers_exif_time_sort():
    base = datetime(2020, 1, 1)
    later = datetime(2020, 1, 2)
    records = [
        ImageRecord(Path("/a/second.png"), later, True),
        ImageRecord(Path("/a/first.png"), base, True),
    ]
    emb = np.eye(2, dtype=np.float32)
    order = order_cluster_indices([0, 1], records, emb)
    assert order == [1, 0]
