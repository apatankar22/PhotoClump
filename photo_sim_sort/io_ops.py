"""Build copy/move plans and execute file operations."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from photo_sim_sort.cluster import expand_noise_to_singletons, renumber_clusters_by_earliest_time
from photo_sim_sort.ingest import ImageRecord
from photo_sim_sort.order import order_cluster_indices


def build_plan(
    records: list[ImageRecord],
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_root: Path,
    flat: bool,
) -> list[tuple[Path, Path]]:
    output_root = output_root.resolve()
    lb = np.asarray(labels, dtype=np.int64)
    n_clusters = int(lb.max()) + 1 if len(lb) else 0
    plans: list[tuple[Path, Path]] = []
    for c in range(n_clusters):
        members = [i for i, x in enumerate(lb) if x == c]
        ordered = order_cluster_indices(members, records, embeddings)
        for j, global_i in enumerate(ordered):
            src = records[global_i].path
            ext = src.suffix if src.suffix else ".jpg"
            name = f"set_{c + 1:02d}_img_{j + 1:02d}{ext}"
            if flat:
                dest = output_root / name
            else:
                dest = output_root / f"set_{c + 1:02d}" / name
            plans.append((src, dest))
    return plans


def run_pipeline_plans(
    records: list[ImageRecord],
    embeddings: np.ndarray,
    labels_dbscan: np.ndarray,
    output_root: Path,
    flat: bool,
) -> list[tuple[Path, Path]]:
    labels = expand_noise_to_singletons(np.asarray(labels_dbscan, dtype=np.int64))
    labels = renumber_clusters_by_earliest_time(labels, records)
    return build_plan(records, embeddings, labels, output_root, flat)


def apply_plans(plans: list[tuple[Path, Path]], *, move: bool) -> None:
    for src, dest in plans:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if move:
            shutil.move(str(src), str(dest))
        else:
            shutil.copy2(str(src), str(dest))
