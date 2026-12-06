"""MakeHuman resource import interface (.obj, .mhm, .mhmat, .mhclo, .target)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from human2sl.core.material_engine import MHCloData, load_mhclo, load_mhmat
from human2sl.core.mesh_engine import extract_group, load_obj
from human2sl.core.models import MaterialData, MeshData, MorphTargetData, TextureData
from human2sl.core.morph_engine import apply_morph_target, load_target
from human2sl.core.texture_engine import load_texture
from human2sl.logging_config import AssetLoadError


@dataclass
class MHMData:
    """Parsed MakeHuman .mhm character preset."""

    name: str
    version: str = ""
    modifiers: Dict[str, float] = field(default_factory=dict)
    skin_material: Optional[str] = None
    skeleton: Optional[str] = None
    attachments: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


@dataclass
class MakeHumanAssetBundle:
    """Loaded MakeHuman model, optional material, texture, mhclo, targets, and warnings."""

    mesh: MeshData
    material: Optional[MaterialData] = None
    diffuse_texture: Optional[TextureData] = None
    mhclo: Optional[MHCloData] = None
    mhm: Optional[MHMData] = None
    applied_targets: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def load_mhm(path: str | Path) -> MHMData:
    """Parse a MakeHuman .mhm character preset file."""
    mhm_path = Path(path)
    if not mhm_path.is_file():
        raise AssetLoadError(f"MHM file not found: {mhm_path}")

    mhm = MHMData(name=mhm_path.stem)
    for raw_line in mhm_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=2)
        key = parts[0]
        if key == "version" and len(parts) >= 2:
            mhm.version = parts[1]
        elif key == "name" and len(parts) >= 2:
            mhm.name = " ".join(parts[1:])
        elif key == "modifier" and len(parts) == 3:
            mhm.modifiers[parts[1]] = float(parts[2])
        elif key == "skinMaterial" and len(parts) >= 2:
            mhm.skin_material = " ".join(parts[1:])
        elif key == "skeleton" and len(parts) >= 2:
            mhm.skeleton = " ".join(parts[1:])
        elif key in ("clothes", "eyes", "eyebrows", "eyelashes", "hair", "teeth", "tongue") and len(parts) >= 2:
            mhm.attachments.append(f"{key}: {' '.join(parts[1:])}")
        elif key == "tags" and len(parts) >= 2:
            mhm.tags.append(" ".join(parts[1:]))

    if not mhm.version and not mhm.modifiers and not mhm.skin_material:
        raise AssetLoadError(f"Unrecognized or empty MHM file: {mhm_path}")
    return mhm


def import_makehuman_obj(
    obj_path: str | Path,
    mhmat_path: str | Path | None = None,
    texture_path: str | Path | None = None,
    mhclo_path: str | Path | None = None,
    target_paths: Optional[List[Path]] = None,
    body_group_only: bool = True,
) -> MakeHumanAssetBundle:
    """Load MakeHuman OBJ mesh, optional targets/mhclo/mhmat/texture, and extract body group."""
    raw_mesh = load_obj(obj_path)
    warnings: List[str] = []
    applied_targets: List[str] = []

    if target_paths:
        for t_path in target_paths:
            morph: MorphTargetData = load_target(t_path, raw_mesh.vertex_count)
            raw_mesh = apply_morph_target(raw_mesh, morph, weight=1.0)
            applied_targets.append(morph.name)

    mesh = raw_mesh
    if body_group_only and "body" in raw_mesh.group_names:
        mesh = extract_group(raw_mesh, "body")

    material: Optional[MaterialData] = None
    diffuse: Optional[TextureData] = None
    mhclo: Optional[MHCloData] = None

    if mhclo_path is not None:
        mhclo = load_mhclo(mhclo_path)

    if mhmat_path is not None:
        material = load_mhmat(mhmat_path)
        if texture_path is None:
            if material.diffuse_texture and material.diffuse_texture.is_file():
                diffuse = load_texture(material.diffuse_texture)
            elif material.diffuse_texture:
                warnings.append(f"Referenced diffuseTexture not found: {material.diffuse_texture}")

    if texture_path is not None:
        diffuse = load_texture(texture_path)

    return MakeHumanAssetBundle(
        mesh=mesh,
        material=material,
        diffuse_texture=diffuse,
        mhclo=mhclo,
        applied_targets=applied_targets,
        warnings=warnings,
    )
