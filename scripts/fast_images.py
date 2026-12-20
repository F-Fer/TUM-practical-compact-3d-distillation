"""Threaded image loading for Solv3R with the same output as solv3r.images.load_images (same PIL decode, EXIF orientation, resize), decoded by a thread pool.

Usage: from fast_images import load_images_threaded; images = load_images_threaded(paths, size=None, workers=8)
PIL's decoder and torch's resize release the GIL, so threads scale; the result is bit-identical (checked by scripts/fast_images_bench.py).
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "solv3r"))
from solv3r.images import model_size, resize  # noqa: E402


def _read(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255


def _read_draft(path, size):
    """Like _read, but a JPEG is decoded at a reduced size (PIL `draft`: the decoder scales by 1/2, 1/4 or 1/8 while decoding, the result stays at least `size`), which is much
    faster for large images. NOT bit-identical to _read: the pixels differ slightly after the resize."""
    im = Image.open(path)
    if im.format == "JPEG":
        rotated = im.getexif().get(274, 1) in (5, 6, 7, 8)  # EXIF orientations that swap width and height
        h, w = size
        im.draft("RGB", (h, w) if rotated else (w, h))
    im = ImageOps.exif_transpose(im).convert("RGB")
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255


def load_images_threaded(paths, size=None, workers=8, draft=False):
    """Images as (S, 3, h, w) in [0, 1], all at the model size of the first image unless size is given (no aspect-ratio warning).
    draft=True: reduced-size JPEG decoding (faster, not bit-identical, see _read_draft)."""
    paths = [str(p) for p in paths]
    with ThreadPoolExecutor(workers) as ex:
        first = _read(paths[0])
        size = size or model_size(*first.shape[-2:])
        read = (lambda p: _read_draft(p, size)) if draft else (lambda p: first if p is paths[0] else _read(p))
        return torch.cat(list(ex.map(lambda p: resize(read(p)[None], size), paths)))
