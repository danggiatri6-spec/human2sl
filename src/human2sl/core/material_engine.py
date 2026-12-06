"""Material Engine: MakeHuman .mhmat and .mhclo parsers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.models import MaterialData
from human2sl.logging_config import AssetLoadError


@dataclass
class MHCloData:
    """Parsed MakeHuman .mhclo proxy/clothing vertex-binding asset."""

    name: str
    uuid: str = ""
    basemesh: str = ""
    obj_file: Optional[Path] = None
    scale_info: Dict[str, Tuple[int, int, float]] = field(default_factory=dict)
    ref_vertex_triplets: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.int32)
    )
    barycentric_weights: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float32)
    )
    offsets: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float32)
    )

    @property
    def vertex_count(self) -> int:
        return int(self.ref_vertex_triplets.shape[0])


def load_mhmat(path: str | Path) -> MaterialData:
    """Parse a MakeHuman .mhmat material file and resolve relative texture paths."""
    mat_path = Path(path)
    if not mat_path.is_file():
        raise AssetLoadError(f"MHMAT file not found: {mat_path}")

    props: Dict[str, str] = {}
    name = mat_path.stem
    diffuse_tex: Optional[Path] = None
    normal_tex: Optional[Path] = None
    specular_tex: Optional[Path] = None
    diffuse_color = (1.0, 1.0, 1.0)
    roughness = 0.5

    for raw_line in mat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        key, val = parts[0].strip(), parts[1].strip()
        if key in props:
            props[key] = f"{props[key]}; {val}"
        else:
            props[key] = val

        if key == "name":
            name = val
        elif key == "diffuseTexture":
            diffuse_tex = (mat_path.parent / val).resolve()
        elif key in ("normalmapTexture", "bumpTexture"):
            normal_tex = (mat_path.parent / val).resolve()
        elif key == "specularTexture":
            specular_tex = (mat_path.parent / val).resolve()
        elif key == "diffuseColor":
            rgb = [float(x) for x in val.split()[:3]]
            if len(rgb) == 3:
                diffuse_color = (rgb[0], rgb[1], rgb[2])
        elif key == "roughness":
            roughness = float(val)
        elif key == "shininess":
            # Approximate roughness inverse when shininess is given without roughness
            props.setdefault("shininess", val)

    return MaterialData(
        name=name,
        diffuse_texture=diffuse_tex,
        normal_texture=normal_tex,
        specular_texture=specular_tex,
        diffuse_color=diffuse_color,
        roughness=roughness,
        properties=props,
    )


def load_mhclo(path: str | Path) -> MHCloData:
    """Parse a MakeHuman .mhclo vertex-binding file."""
    clo_path = Path(path)
    if not clo_path.is_file():
        raise AssetLoadError(f"MHCLO file not found: {clo_path}")

    name = clo_path.stem
    uuid = ""
    basemesh = ""
    obj_file: Optional[Path] = None
    scale_info: Dict[str, Tuple[int, int, float]] = {}

    triplets: List[Tuple[int, int, int]] = []
    weights: List[Tuple[float, float, float]] = []
    offsets: List[Tuple[float, float, float]] = []
    in_verts = False

    for raw_line in clo_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split()
        if not in_verts:
            tag = parts[0]
            if tag == "name" and len(parts) >= 2:
                name = " ".join(parts[1:])
            elif tag == "uuid" and len(parts) >= 2:
                uuid = parts[1]
            elif tag == "basemesh" and len(parts) >= 2:
                basemesh = parts[1]
            elif tag == "obj_file" and len(parts) >= 2:
                obj_file = (clo_path.parent / " ".join(parts[1:])).resolve()
            elif tag in ("x_scale", "y_scale", "z_scale") and len(parts) >= 4:
                scale_info[tag] = (int(parts[1]), int(parts[2]), float(parts[3]))
            elif tag == "verts":
                in_verts = True
        else:
            if len(parts) == 9:
                triplets.append((int(parts[0]), int(parts[1]), int(parts[2])))
                weights.append((float(parts[3]), float(parts[4]), float(parts[5])))
                offsets.append((float(parts[6]), float(parts[7]), float(parts[8])))
            elif len(parts) == 1:
                # Single-vertex index binding (exact match)
                vi = int(parts[0])
                triplets.append((vi, vi, vi))
                weights.append((1.0, 0.0, 0.0))
                offsets.append((0.0, 0.0, 0.0))
            elif parts[0] == "delete_verts":
                break

    if not in_verts and not triplets:
        raise AssetLoadError(f"MHCLO file missing 'verts' section: {clo_path}")

    return MHCloData(
        name=name,
        uuid=uuid,
        basemesh=basemesh,
        obj_file=obj_file,
        scale_info=scale_info,
        ref_vertex_triplets=np.asarray(triplets, dtype=np.int32),
        barycentric_weights=np.asarray(weights, dtype=np.float32),
        offsets=np.asarray(offsets, dtype=np.float32),
    )
