"""Material Engine: MakeHuman .mhmat / .mhclo parsing into MaterialData."""

from __future__ import annotations

from pathlib import Path

from human2sl.core.models import MaterialData
from human2sl.logging_config import AssetLoadError


def load_mhmat(path: str | Path) -> MaterialData:
    """Parse a MakeHuman .mhmat material file and resolve relative texture paths."""
    mat_path = Path(path)
    if not mat_path.is_file():
        raise AssetLoadError(f"MHMAT file not found: {mat_path}")

    props: dict[str, str] = {}
    name = mat_path.stem
    diffuse_tex: Path | None = None
    normal_tex: Path | None = None
    specular_tex: Path | None = None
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
        props[key] = val

        if key == "name":
            name = val
        elif key == "diffuseTexture":
            diffuse_tex = (mat_path.parent / val).resolve()
        elif key == "normalmapTexture":
            normal_tex = (mat_path.parent / val).resolve()
        elif key == "specularTexture":
            specular_tex = (mat_path.parent / val).resolve()
        elif key == "diffuseColor":
            rgb = [float(x) for x in val.split()[:3]]
            if len(rgb) == 3:
                diffuse_color = (rgb[0], rgb[1], rgb[2])
        elif key == "roughness":
            roughness = float(val)

    return MaterialData(
        name=name,
        diffuse_texture=diffuse_tex,
        normal_texture=normal_tex,
        specular_texture=specular_tex,
        diffuse_color=diffuse_color,
        roughness=roughness,
        properties=props,
    )
