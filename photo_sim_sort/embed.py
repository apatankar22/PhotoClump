"""CLIP embeddings with batching, L2 normalization, and optional disk cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from photo_sim_sort.ingest import ImageRecord

_CACHE_VERSION = 1


def pick_device(preferred: str | None) -> torch.device:
    if preferred and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_clip(
    model_name: str, device: torch.device
) -> tuple[CLIPModel, CLIPProcessor]:
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name)
    model.eval()
    model.to(device)
    return model, processor


def _load_rgb(path: Path, max_side: int = 1024) -> Image.Image:
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        return img.copy()


@torch.inference_mode()
def embed_paths_batched(
    records: list[ImageRecord],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    n = len(records)
    if n == 0:
        return np.zeros((0, model.config.projection_dim), dtype=np.float32)
    dim = model.config.projection_dim
    out = np.zeros((n, dim), dtype=np.float32)
    for start in range(0, n, batch_size):
        batch_paths = [records[i].path for i in range(start, min(start + batch_size, n))]
        images = [_load_rgb(p) for p in batch_paths]
        inputs = processor(images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        raw = model.get_image_features(**inputs)
        feats = raw if isinstance(raw, torch.Tensor) else raw.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        out[start : start + len(images)] = feats.float().cpu().numpy()
    return out


def _stat_fingerprint(path: Path) -> tuple[float, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime, st.st_size)
    except OSError:
        return None


def load_cache(cache_path: Path, records: list[ImageRecord]) -> np.ndarray | None:
    if not cache_path.is_file():
        return None
    try:
        data = np.load(cache_path, allow_pickle=True)
        if int(data["version"]) != _CACHE_VERSION:
            return None
        meta = json.loads(str(data["meta_json"]))
        by_path: dict[str, tuple[float, int, int]] = {}
        for e in meta["entries"]:
            by_path[e["path"]] = (e["mtime"], e["size"], e["row"])
        emb = np.asarray(data["embeddings"], dtype=np.float32)
        out = np.zeros((len(records), emb.shape[1]), dtype=np.float32)
        for i, rec in enumerate(records):
            key = str(rec.path.resolve())
            if key not in by_path:
                return None
            mtime, size, row = by_path[key]
            fp = _stat_fingerprint(rec.path)
            if fp is None or fp[0] != mtime or fp[1] != size:
                return None
            if row < 0 or row >= emb.shape[0]:
                return None
            out[i] = emb[row]
        return out
    except (OSError, KeyError, ValueError, json.JSONDecodeError, TypeError):
        return None


def save_cache(cache_path: Path, records: list[ImageRecord], embeddings: np.ndarray) -> None:
    entries = []
    for i, rec in enumerate(records):
        fp = _stat_fingerprint(rec.path)
        mtime = fp[0] if fp else 0.0
        size = fp[1] if fp else 0
        entries.append(
            {
                "path": str(rec.path.resolve()),
                "row": i,
                "mtime": mtime,
                "size": size,
            }
        )
    meta_json = json.dumps({"entries": entries}, separators=(",", ":"))
    cache_path = cache_path.with_suffix(".npz") if cache_path.suffix.lower() != ".npz" else cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        version=np.array(_CACHE_VERSION),
        meta_json=np.array(meta_json),
        embeddings=embeddings.astype(np.float32),
    )


def get_embeddings(
    records: list[ImageRecord],
    model_name: str,
    device: torch.device,
    batch_size: int,
    cache_path: Path | None,
) -> np.ndarray:
    if cache_path is not None:
        path = (
            cache_path.with_suffix(".npz")
            if cache_path.suffix.lower() != ".npz"
            else cache_path
        )
        cached = load_cache(path, records)
        if cached is not None:
            return cached
    model, processor = load_clip(model_name, device)
    emb = embed_paths_batched(records, model, processor, device, batch_size=batch_size)
    if cache_path is not None:
        path = (
            cache_path.with_suffix(".npz")
            if cache_path.suffix.lower() != ".npz"
            else cache_path
        )
        save_cache(path, records, emb)
    return emb
