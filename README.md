# PhotoClump

PhotoClump is a local prototype for browsing and organizing photo libraries by visual similarity. It generates an offline browser report from a folder of photos and can also group, order, and copy photos into consistently named sets.

## Concepts for Apple Photos

- **Related Photos.** Open a photo and discover visually similar shots from months or years earlier. The prototype demonstrates the idea through Visual Echoes, a report that pairs similar images with capture dates at least 90 days apart.
- **Album Highlights.** See a large album as a handful of distinct shots, then open the group behind any highlight. The prototype's Six-Shot Shortlist selects up to six representative photos and shows how many images each one represents.

Supported formats include JPG, JPEG, PNG, and HEIC.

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

## Try the prototype

```bash
organize-photos --input /path/to/photos --review review.html
```

Open `review.html` in your browser. The report works offline after generation and embeds reduced-size copies of the photos it displays.

- **Six-shot shortlist.** Skim up to six visually distinct photos and see how many photos each represents. The report skips extra picks once everything closely resembles a photo already on the shortlist.
- **Photo duels.** Pick your favorite from two similar shots. The winner faces the next shot in the group until you have a keeper. Picks stay in the open report for that session.
- **Visual echoes.** Discover lookalike images taken at least 90 days apart, such as two visits to the same spot. This uses capture dates from EXIF and CLIP similarity.
- **Visual trail.** Start at the earliest shot and hop to the most visually similar unused scene, with one shot per cluster.
- **Palette hunt.** Open a color swatch to find up to six shots where that color covers the most of the frame.

Review-only mode leaves the source photos untouched. If you also pass `--output`, the CLI prints the normal copy plan. Add `--apply` to run it. Use a new filename for each report.

## Organize photos into folders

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

## CLI options (summary)

```text
organize-photos --help
```

- `--review` writes a standalone HTML report.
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

