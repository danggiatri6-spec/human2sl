"""SL Export Engine: Second Life export contract and asset pre-flight validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from human2sl.core.models import MeshData, SkeletonData, TextureData, WeightData
from human2sl.core.skeleton_engine import validate_skeleton_for_sl
from human2sl.core.weight_engine import validate_weights_for_sl
from human2sl.logging_config import ExportError
from human2sl.specs.sl_spec import SL_SUPPORTED_TEXTURE_SIZES


@dataclass
class SLExportPackage:
    """Bundle of assets prepared for Second Life export."""

    mesh: MeshData
    diffuse_texture: Optional[TextureData] = None
    skeleton: Optional[SkeletonData] = None
    weights: Optional[WeightData] = None
    output_dir: Path = Path("export")
    asset_name: str = "avatar_part"


@dataclass
class ExportValidationResult:
    """Result of pre-export Second Life compatibility checks."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def validate_sl_export_package(package: SLExportPackage) -> ExportValidationResult:
    """Validate mesh, texture, skeleton, and weights against SL export rules."""
    errors: List[str] = []
    warnings: List[str] = []

    try:
        package.mesh.validate()
    except Exception as exc:
        errors.append(f"Mesh validation failed: {exc}")

    if not package.mesh.has_uvs:
        warnings.append("Mesh has no UV coordinates; SL texture mapping will be missing.")

    if package.diffuse_texture is not None:
        w, h = package.diffuse_texture.width, package.diffuse_texture.height
        if (w != h) or (w not in SL_SUPPORTED_TEXTURE_SIZES):
            warnings.append(
                f"Texture size {w}x{h} is not a standard SL target size {SL_SUPPORTED_TEXTURE_SIZES}."
            )

    if package.skeleton is not None:
        skel_issues = validate_skeleton_for_sl(package.skeleton)
        warnings.extend(skel_issues)

    if package.weights is not None:
        try:
            validate_weights_for_sl(package.weights)
        except Exception as exc:
            errors.append(f"Weight validation failed: {exc}")

    return ExportValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)


def export_sl_collada_stub(package: SLExportPackage) -> Path:
    """Interface placeholder for Phase 4 autonomous Collada (.dae) export."""
    result = validate_sl_export_package(package)
    if not result.is_valid:
        raise ExportError("; ".join(result.errors))
    raise NotImplementedError(
        "Full Collada (.dae) generation will be implemented in Phase 4 (feat/rigging-export)."
    )
