"""
Image processing utilities for the FloorMind preprocessing pipeline.

Design note: image *augmentation* (random flips, colour jitter, etc.) belongs
in the DataLoader, not here.  This module only handles deterministic,
lossless normalisation that must be consistent across the entire dataset.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

from PIL import Image

logger = logging.getLogger(__name__)


def resize_with_padding(
    image: Image.Image,
    target_size: Tuple[int, int] = (512, 512),
    pad_color: Tuple[int, int, int] = (255, 255, 255),
) -> Tuple[Image.Image, float, int, int]:
    """
    Resize an image to target_size while preserving aspect ratio.
    The empty space is filled with pad_color (white for floor plans).

    Returns
    -------
    processed : PIL.Image
        512×512 (or target_size) padded image.
    scale : float
        Uniform scale factor applied to the original image.
        SVG polygon coordinates must be multiplied by this value.
    x_offset : int
        Horizontal padding offset in pixels (left margin).
    y_offset : int
        Vertical padding offset in pixels (top margin).

    To map an original-space SVG polygon point (x_svg, y_svg) to the
    processed 512×512 image coordinate space:
        x_512 = x_svg * scale + x_offset
        y_512 = y_svg * scale + y_offset

    This is valid when the SVG canvas dimensions match the source image
    dimensions — which is true for CubiCasa5K (SVG is generated at the same
    resolution as the PNG raster).
    """
    target_w, target_h = target_size
    orig_w, orig_h = image.size

    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)

    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", target_size, pad_color)
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas.paste(resized, (x_offset, y_offset))

    return canvas, scale, x_offset, y_offset


def compute_svg_polygon_transform(
    svg_canvas_w: float,
    svg_canvas_h: float,
    target_size: Tuple[int, int] = (512, 512),
) -> Tuple[float, int, int]:
    """
    Compute the (scale, x_offset, y_offset) transform that maps SVG coordinate
    space → target_size image space.

    This is the correct transform for polygon coordinates because it is derived
    from the SVG canvas dimensions, which define the SVG coordinate system.
    The image resize may use different source dimensions (F1_original.png may be
    higher-resolution than the SVG canvas), so image and polygon transforms can
    differ.  Always use THIS function for polygon/centroid normalisation.

    Usage:
        scale, xoff, yoff = compute_svg_polygon_transform(svg_w, svg_h)
        x_512 = x_svg * scale + xoff
        y_512 = y_svg * scale + yoff
    """
    target_w, target_h = target_size
    scale = min(target_w / max(svg_canvas_w, 1.0), target_h / max(svg_canvas_h, 1.0))
    x_offset = int((target_w - svg_canvas_w * scale) / 2)
    y_offset = int((target_h - svg_canvas_h * scale) / 2)
    return scale, x_offset, y_offset


def save_image(image: Image.Image, path: Path) -> None:
    """Save a PIL image; creates parent directories automatically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # PNG with maximum lossless compression (optimize=True uses zlib best).
    image.save(path, format="PNG", optimize=True)
    logger.debug("Saved image → %s", path)
