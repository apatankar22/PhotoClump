PhotoClump
==========

Group visually similar photos (bursts / scenes), order them within each group, and copy them into a new folder with consistent names like `set_01_img_01.jpg`.

## Features

- **CLIP-based similarity**: uses a pretrained CLIP vision encoder to embed each image.
- **DBSCAN clustering**: automatically finds groups of related photos, with singleton photos handled as their own sets.
- **Smart ordering**: sorts within each set by EXIF timestamp when available, otherwise by greedy nearest-neighbor in embedding space.
- **Safe by default**: dry-run mode prints the planned `src -> dest` mapping without touching your files.
- **Copy vs move**: copies by default; only moves when you explicitly ask for in-place operation.

Supported formats: `JPG`, `JPEG`, `PNG`, `HEIC` (via `pillow-heif`).

## Installation

Clone the repo and install the CLI:

```bash
git clone https://github.com/apatankar22/PhotoClump.git
cd PhotoClump
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

This installs the `organize-photos` CLI into the virtualenv.

## Basic usage

**Dry run** (no files are written):

```bash
source .venv/bin/activate
organize-photos \
  --input /path/to/photos \
  --output /path/to/organized \
  --cache /path/to/embeddings_cache.npz
```

This will:

- Discover images recursively under `--input`.
- Compute (or load) CLIP embeddings from `--cache`.
- Cluster with DBSCAN on cosine distance.
- Print lines like:

```text
/path/to/photos/IMG_0001.JPG -> /path/to/organized/set_01/set_01_img_01.JPG
```

**Real run (copy)**:

```bash
source .venv/bin/activate
organize-photos \
  --input /path/to/photos \
  --output /path/to/organized \
  --cache /path/to/embeddings_cache.npz \
  --apply
```

- Because `--in-place` is **not** set, files are **copied** using `shutil.copy2`.
- Output structure (default):
  - `organized/set_01/set_01_img_01.jpg`
  - `organized/set_01/set_01_img_02.jpg`
  - `organized/set_02/set_02_img_01.jpg`

To get a flat layout with no `set_XX/` folders:

```bash
organize-photos \
  --input /path/to/photos \
  --output /path/to/organized_flat \
  --cache /path/to/embeddings_cache.npz \
  --flat \
  --apply
```

## Review your photos

```bash
organize-photos --input /path/to/photos --review review.html
```

Open `review.html` in your browser. The report works offline after generation and embeds reduced-size copies of the photos it displays.

- **Find the match.** Guess which of three photos is the closest visual match to a shot from your folder. Rounds use cross-date matches with two distinct alternatives.
- **Six-shot shortlist.** Skim up to six visually distinct photos and see how many photos each represents. The report skips extra picks once everything closely resembles a photo already on the shortlist.
- **Photo duels.** Pick your favorite from two similar shots. The winner faces the next shot in the group until you have a keeper. Picks stay in the open report for that session.
- **Visual echoes.** Discover lookalike images taken at least 90 days apart, such as two visits to the same spot. This uses capture dates from EXIF and CLIP similarity.

- **Visual trail.** Start at the earliest shot and hop to the most visually similar unused scene, with one shot per cluster.
- **Palette hunt.** Open a color swatch to find up to six shots where that color covers the most of the frame.

Review-only mode leaves the source photos untouched. If you also pass `--output`, the CLI prints the normal copy plan. Add `--apply` to run it. Use a new filename for each report.

## CLI options (summary)

```text
organize-photos --help
```

Key flags:

- `--input`: root directory to scan (required).
- `--output`: destination root (required for copy plans).
- `--in-place`: move files inside `--input` instead of copying; **omit this** if you only want copies.
- `--apply`: actually copy/move files. Without this, the copy/move plan is a dry run.
- `--flat`: put all files directly under `--output` instead of `set_XX/` subfolders.
- `--eps`: DBSCAN eps on cosine distance (default `0.2`).
- `--min-samples`: DBSCAN `min_samples` (default `2`).
- `--model`: CLIP model id (default `openai/clip-vit-base-patch32`).
- `--device`: `auto`, `cpu`, `cuda`, or `mps`.
- `--batch-size`: batch size for embedding (default `8`).
- `--cache`: `.npz` file path for embedding cache (optional but recommended).

## Notes

- First run will download the CLIP model from Hugging Face; later runs reuse it and optionally reuse embeddings from `--cache`.
- EXIF timestamps are used when available; otherwise file modification time is used as a fallback.
- Singleton images (not clustered with any others) become their own `set_XX` group so everything gets a consistent name.

