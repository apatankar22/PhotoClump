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


def test_review_only_uses_capture_dates_and_preserves_sources(tmp_path, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    for name, capture_date in [
        ("earlier & shot.jpg", "2024:01:01 12:00:00"),
        ("later.jpg", "2024:07:01 12:00:00"),
        ("undated.jpg", None),
    ]:
        image = Image.new("RGB", (8, 8))
        exif = image.getexif()
        if capture_date:
            exif[36867] = capture_date
        image.save(photos / name, exif=exif)

    originals = {p.name: p.read_bytes() for p in photos.iterdir()}
    monkeypatch.setattr(
        cli, "get_embeddings", lambda *args, **kwargs: np.array([[1, 0]] * 3, dtype=float)
    )
    report = tmp_path / "review.html"
    arguments = ["--input", str(photos), "--review", str(report)]

    assert cli.main(arguments) == 0
    html = report.read_text()
    duels, rest = html.split("<h2>Photo duels</h2>")[1].split("<h2>Visual echoes</h2>")
    echoes, _ = rest.split("<h2>Visual trail</h2>")
    assert duels.count('data:image/jpeg;base64,') == 3
    assert "earlier &amp; shot.jpg" in echoes
    assert "later.jpg" in echoes
    assert "undated.jpg" not in echoes
    assert cli.main(arguments) == 2
    assert report.read_text() == html
    assert {p.name: p.read_bytes() for p in photos.iterdir()} == originals


def test_review_trail_skips_repeat_scenes_and_palette_ranks_coverage(tmp_path, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    for i, color in enumerate(("red", "red", "blue", "green")):
        image = Image.new("RGB", (16, 16), color)
        if i == 0:
            image.paste("white", (0, 0, 8, 16))
        exif = image.getexif()
        exif[36867] = f"2024:01:0{i + 1} 00:00:00"
        image.save(photos / f"frame-{i}.png", exif=exif)

    vectors = np.array([[1, 0], [1, 0], [0.6, 0.8], [-0.6, 0.8]])
    monkeypatch.setattr(cli, "get_embeddings", lambda *args, **kwargs: vectors)
    report = tmp_path / "review.html"
    assert cli.main(["--input", str(photos), "--review", str(report)]) == 0

    trail, palettes = report.read_text().split("<h2>Visual trail</h2>")[1].split("<h2>Palette hunt</h2>")
    assert "frame-1.png" not in trail
    assert trail.index("frame-0.png") < trail.index("frame-2.png") < trail.index("frame-3.png")
    red = palettes.split(">Red</summary>")[1].split("</details>")[0]
    assert red.index("frame-1.png") < red.index("frame-0.png")
    assert "frame-2.png" not in red
