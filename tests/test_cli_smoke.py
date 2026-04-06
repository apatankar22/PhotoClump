"""Smoke test: CLI dry-run with mocked embeddings (no CLIP download)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from photo_sim_sort import cli


def test_cli_dry_run_no_clip(tmp_path, monkeypatch):
    img_dir = tmp_path / "in"
    img_dir.mkdir()
    for i in range(3):
        p = img_dir / f"{i}.png"
        Image.new("RGB", (8, 8), color=(10 + i * 20, 0, 0)).save(p)

    emb = np.zeros((3, 512), dtype=np.float32)
    rng = np.random.default_rng(0)
    u = rng.standard_normal(512).astype(np.float32)
    u = u / np.linalg.norm(u)
    emb[0] = u
    emb[1] = u + 1e-5 * rng.standard_normal(512).astype(np.float32)
    emb[1] = emb[1] / np.linalg.norm(emb[1])
    w = rng.standard_normal(512).astype(np.float32)
    w = w - float(np.dot(w, u)) * u
    emb[2] = w / np.linalg.norm(w)

    monkeypatch.setattr(cli, "get_embeddings", lambda *a, **k: emb)

    out = tmp_path / "out"
    code = cli.main(
        [
            "--input",
            str(img_dir),
            "--output",
            str(out),
            "--eps",
            "0.2",
            "--min-samples",
            "2",
        ]
    )
    assert code == 0
