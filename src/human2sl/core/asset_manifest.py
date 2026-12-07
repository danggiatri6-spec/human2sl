"""Reproducible manifest generation and COLLADA sidecar validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

from human2sl.core.models import TextureData

COLLADA_NS = "http://www.collada.org/2005/11/COLLADASchema"


def collada_image_files(dae_path: str | Path) -> list[Path]:
    """Return local image files referenced by COLLADA library_images."""
    dae = Path(dae_path)
    if not dae.is_file():
        raise FileNotFoundError(f"Exported DAE does not exist: {dae}")
    root = ET.parse(dae).getroot()
    ns = {"c": COLLADA_NS}
    result: list[Path] = []
    for node in root.findall("c:library_images/c:image/c:init_from", ns):
        value = (node.text or "").strip()
        if not value:
            raise ValueError("COLLADA image has an empty init_from reference")
        parsed = urlsplit(value)
        if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
            raise ValueError(f"External or non-file COLLADA image reference is unsupported: {value}")
        relative = Path(unquote(parsed.path.replace("\\\\", "/")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"COLLADA image reference escapes the export directory: {value}")
        target = (dae.parent / relative).resolve()
        try:
            target.relative_to(dae.parent.resolve())
        except ValueError as exc:
            raise ValueError(f"COLLADA image reference escapes the export directory: {value}") from exc
        if not target.is_file():
            raise FileNotFoundError(f"COLLADA image file referenced by DAE is missing: {value}")
        result.append(target)
    return sorted(set(result), key=lambda item: item.as_posix())


def validate_collada_asset_references(dae_path: str | Path) -> list[Path]:
    """Validate every local image reference and return resolved sidecar paths."""
    return collada_image_files(dae_path)


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    try:
        relative = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        relative = path.name
    return {"path": relative, "size_bytes": size, "sha256": digest.hexdigest()}


def write_export_manifest(package, dae_path: str | Path) -> Path:
    """Write manifest.json beside the DAE; manifest does not hash itself."""
    dae = Path(dae_path)
    root = Path(package.output_dir).resolve()
    texture_files = validate_collada_asset_references(dae)
    files = [dae, *texture_files]
    records = [_file_record(path, root) for path in sorted(set(files), key=lambda p: p.as_posix())]

    mesh = package.mesh
    weights = package.weights
    skeleton = package.skeleton
    texture: dict[str, Any] | None = None
    if isinstance(package.diffuse_texture, TextureData):
        texture = {
            "width": package.diffuse_texture.width,
            "height": package.diffuse_texture.height,
            "channels": package.diffuse_texture.channels,
            "dtype": str(package.diffuse_texture.pixels.dtype),
        }

    manifest = {
        "schema_version": 1,
        "application": "human2sl",
        "asset_name": package.asset_name,
        "format": "COLLADA 1.4.1",
        "coordinate_system": {"unit": "meter", "up_axis": "Z_UP"},
        "mesh": {
            "name": mesh.name,
            "vertex_count": mesh.vertex_count,
            "face_count": mesh.face_count,
            "uv_count": int(mesh.uvs.shape[0]),
            "has_face_uv_indices": mesh.face_uv_indices is not None,
        },
        "rig": {
            "skeleton_bone_count": len(getattr(skeleton, "bones", {})) if skeleton is not None else 0,
            "weight_bone_count": len(weights.bone_names) if weights is not None else 0,
            "weight_vertex_count": int(weights.vertex_bone_indices.shape[0]) if weights is not None else 0,
            "max_influences_per_vertex": (
                int((weights.vertex_bone_weights > 0).sum(axis=1).max())
                if weights is not None and weights.vertex_bone_weights.size else 0
            ),
        },
        "texture": texture,
        "files": records,
        "source_files": [],
    }
    source_path = getattr(package.diffuse_texture, "source_path", None)
    if source_path and Path(source_path).is_file():
        manifest["source_files"].append(_file_record(Path(source_path), root))
    output = root / "manifest.json"
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return output
