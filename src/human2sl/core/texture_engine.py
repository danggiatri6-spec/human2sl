"""Texture Engine: PNG/JPG/TGA I/O and diagnostic texture generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from human2sl.core.models import TextureData
from human2sl.logging_config import AssetLoadError


def load_texture(path: str | Path) -> TextureData:
    """Load an image file (PNG, JPG, TGA, BMP) into RGBA TextureData."""
    tex_path = Path(path)
    if not tex_path.is_file():
        raise AssetLoadError(f"Texture file not found: {tex_path}")
    try:
        with Image.open(tex_path) as img:
            rgba = img.convert("RGBA")
            pixels = np.asarray(rgba, dtype=np.uint8)
    except Exception as exc:
        raise AssetLoadError(f"Failed to load texture {tex_path}: {exc}") from exc

    return TextureData(pixels=pixels, name=tex_path.stem, source_path=tex_path)


def validate_texture_data(texture: TextureData) -> None:
    """Reject pixel buffers that cannot be represented as a valid SL RGB/RGBA texture."""
    pixels = np.asarray(texture.pixels)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise AssetLoadError(
            f"Texture '{texture.name}' must have shape (height, width, 3|4); got {pixels.shape}."
        )
    if pixels.shape[0] <= 0 or pixels.shape[1] <= 0:
        raise AssetLoadError(f"Texture '{texture.name}' has an empty image dimension.")
    if pixels.dtype != np.uint8:
        raise AssetLoadError(
            f"Texture '{texture.name}' pixels must use uint8 values; got {pixels.dtype}."
        )


def save_texture(texture: TextureData, path: str | Path) -> Path:
    """Save validated RGB/RGBA TextureData to disk."""
    validate_texture_data(texture)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(texture.pixels, mode="RGBA" if texture.channels == 4 else "RGB")
    img.save(out_path)
    return out_path


def create_checker_texture(size: int = 512, tile_size: int = 32) -> TextureData:
    """Generate an RGBA UV-checkerboard texture for offline 3D preview."""
    y_idx, x_idx = np.indices((size, size))
    checker = ((x_idx // tile_size) + (y_idx // tile_size)) % 2
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    pixels[checker == 0] = (210, 214, 220, 255)
    pixels[checker == 1] = (110, 120, 138, 255)
    return TextureData(pixels=pixels, name="uv_checker")
