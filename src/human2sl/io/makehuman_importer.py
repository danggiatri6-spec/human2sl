"""MakeHuman resource import interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from human2sl.core.material_engine import load_mhmat
from human2sl.core.mesh_engine import load_obj
from human2sl.core.models import MaterialData, MeshData, TextureData
from human2sl.core.texture_engine import load_texture


@dataclass
class MakeHumanAssetBundle:
    """Loaded MakeHuman model, optional material, and optional diffuse texture."""

    mesh: MeshData
    material: Optional[MaterialData] = None
    diffuse_texture: Optional[TextureData] = None


def import_makehuman_obj(
    obj_path: str | Path,
    mhmat_path: str | Path | None = None,
    texture_path: str | Path | None = None,
) -> MakeHumanAssetBundle:
    """Load a MakeHuman OBJ mesh and optionally its MHMAT material / diffuse texture."""
    mesh = load_obj(obj_path)
    material: Optional[MaterialData] = None
    diffuse: Optional[TextureData] = None

    if mhmat_path is not None:
        material = load_mhmat(mhmat_path)
        if texture_path is None and material.diffuse_texture and material.diffuse_texture.is_file():
            diffuse = load_texture(material.diffuse_texture)

    if texture_path is not None:
        diffuse = load_texture(texture_path)

    return MakeHumanAssetBundle(mesh=mesh, material=material, diffuse_texture=diffuse)
