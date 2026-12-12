"""CLI: group similar photos, order within clusters, copy or move with stable names."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from photo_sim_sort.cluster import cluster_embeddings
from photo_sim_sort.embed import get_embeddings, pick_device
from photo_sim_sort.ingest import discover_images, load_records
from photo_sim_sort.io_ops import apply_plans, run_pipeline_plans
from photo_sim_sort.review import write_review


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Group visually similar images with CLIP + DBSCAN, order within each group, "
            "and assign names set_XX_img_YY. Default is dry-run; use --apply to write files."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Root directory to scan for images (recursive).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for organized files (required unless --in-place).",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Move files under --input into set folders (same as output root = input).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform copy/move. Without this, only print the planned mapping.",
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Write set_XX_img_YY.ext directly under output instead of output/set_XX/.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=0.2,
        help="DBSCAN eps for cosine distance (1 - cosine similarity).",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=2,
        help="DBSCAN min_samples.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model id.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="torch device: auto, cpu, cuda, mps, ...",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for CLIP embedding.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Path to .npz embedding cache (created/reused).",
    )
    parser.add_argument(
        "--review",
        type=Path,
        help="Write a local HTML review with photo duels and visual echoes.",
    )
    args = parser.parse_args(argv)

    input_root = args.input.resolve()
    if not input_root.is_dir():
        print(f"error: --input is not a directory: {input_root}", file=sys.stderr)
        return 2

    if args.review is not None and args.review.suffix.lower() != ".html":
        parser.error("--review requires a path ending in .html")

    if args.in_place:
        output_root = input_root
        move = True
    else:
        if args.output is None and (args.review is None or args.apply):
            print("error: --output is required unless using --in-place or review only", file=sys.stderr)
            return 2
        output_root = args.output.resolve() if args.output is not None else None
        move = False

    paths = discover_images(input_root)
    if not paths:
        print("No images found (jpg, jpeg, png, heic).")
        return 0

    records = load_records(paths)
    device = pick_device(None if args.device == "auto" else args.device)

    embeddings = get_embeddings(
        records,
        args.model,
        device,
        batch_size=args.batch_size,
        cache_path=args.cache,
    )
    labels = cluster_embeddings(embeddings, eps=args.eps, min_samples=args.min_samples)
    if args.review is not None:
        try:
            write_review(args.review, input_root, records, embeddings, labels)
        except OSError as error:
            print(f"error: could not write review: {error}", file=sys.stderr)
            return 2
        print(f"Review written to {args.review}", file=sys.stderr)

    if output_root is None:
        return 0

    plans = run_pipeline_plans(
        records, embeddings, labels, output_root, flat=args.flat
    )

    for src, dest in plans:
        print(f"{src} -> {dest}")

    if args.apply:
        apply_plans(plans, move=move)
        print(f"Done ({'move' if move else 'copy'}).", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
