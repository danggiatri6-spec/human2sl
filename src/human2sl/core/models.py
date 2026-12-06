"""Unified internal data structures for Mesh, UV, Texture, Material, Skeleton, Weight, and Morph."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.logging_config import ValidationError


@dataclass
class MeshData:
    """Internal 3D mesh representation preserving vertex, UV, and normal face indices.

    Attributes:
        name: Logical mesh name (e.g. 'head', 'body', or object name from OBJ).
        positions: Float32 array of shape (V, 3).
        uvs: Float32 array of shape (T, 2). May be empty (0, 2) if mesh has no UVs.
        normals: Float32 array of shape (N, 3). May be empty (0, 3).
        face_vertex_indices: Int32 array of shape (F, 3) referencing `positions`.
        face_uv_indices: Optional Int32 array of shape (F, 3) referencing `uvs`.
        face_normal_indices: Optional Int32 array of shape (F, 3) referencing `normals`.
        group_names: Ordered list of group names (from OBJ `g`).
        face_group_indices: Optional Int32 array of shape (F,) referencing `group_names`.
        material_names: Ordered list of material names (from OBJ `usemtl`).
        face_material_indices: Optional Int32 array of shape (F,) referencing `material_names`.
        source_vertex_indices: Optional Int32 array of shape (V,) mapping to parent mesh vertex indices.
        source_uv_indices: Optional Int32 array of shape (T,) mapping to parent mesh UV indices.
    """

    name: str
    positions: NDArray[np.float32]
    uvs: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float32))
    normals: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    face_vertex_indices: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.int32)
    )
    face_uv_indices: Optional[NDArray[np.int32]] = None
    face_normal_indices: Optional[NDArray[np.int32]] = None
    group_names: List[str] = field(default_factory=list)
    face_group_indices: Optional[NDArray[np.int32]] = None
    material_names: List[str] = field(default_factory=list)
    face_material_indices: Optional[NDArray[np.int32]] = None
    source_vertex_indices: Optional[NDArray[np.int32]] = None
    source_uv_indices: Optional[NDArray[np.int32]] = None
    object_transform: NDArray[np.float32] = field(default_factory=lambda: np.eye(4, dtype=np.float32))
    legacy_skin_weights: Optional[NDArray[np.float32]] = None
    skin_joint_names: List[str] = field(default_factory=list)

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.face_vertex_indices.shape[0])

    @property
    def has_uvs(self) -> bool:
        return self.uvs.shape[0] > 0 and self.face_uv_indices is not None

    @property
    def has_normals(self) -> bool:
        return self.normals.shape[0] > 0 and self.face_normal_indices is not None

    def bounding_box(self) -> Tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Return (min_xyz, max_xyz) bounding box of vertex positions."""
        if self.vertex_count == 0:
            zero = np.zeros(3, dtype=np.float32)
            return zero, zero
        return self.positions.min(axis=0), self.positions.max(axis=0)

    def validate(self) -> None:
        """Validate array shapes and index bounds."""
        if self.object_transform.shape != (4, 4) or not np.all(np.isfinite(self.object_transform)):
            raise ValidationError("object_transform must be a finite 4x4 matrix")
        if self.legacy_skin_weights is not None and self.legacy_skin_weights.shape != (self.vertex_count,):
            raise ValidationError("legacy_skin_weights must contain one packed value per vertex")
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValidationError(f"positions must have shape (V, 3), got {self.positions.shape}")
        if self.face_vertex_indices.ndim != 2 or self.face_vertex_indices.shape[1] != 3:
            raise ValidationError(
                f"face_vertex_indices must have shape (F, 3), got {self.face_vertex_indices.shape}"
            )
        if self.face_count > 0:
            max_v = int(self.face_vertex_indices.max())
            min_v = int(self.face_vertex_indices.min())
            if min_v < 0 or max_v >= self.vertex_count:
                raise ValidationError(
                    f"face_vertex_indices out of bounds [0, {self.vertex_count - 1}]: [{min_v}, {max_v}]"
                )
        if self.face_uv_indices is not None:
            if self.face_uv_indices.shape != self.face_vertex_indices.shape:
                raise ValidationError("face_uv_indices shape must match face_vertex_indices")
            if self.face_count > 0 and self.uvs.shape[0] > 0:
                valid = self.face_uv_indices[self.face_uv_indices >= 0]
                if valid.size > 0 and int(valid.max()) >= self.uvs.shape[0]:
                    raise ValidationError("face_uv_indices out of bounds for uvs")


@dataclass
class UVMapData:
    """Unified UV map representation for analysis, preview, and remapping."""

    uvs: NDArray[np.float32]
    face_uv_indices: NDArray[np.int32]
    layout_name: str = "makehuman"
    target_resolution: int = 1024

    @property
    def uv_count(self) -> int:
        return int(self.uvs.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.face_uv_indices.shape[0])

    def uv_bounds(self) -> Tuple[NDArray[np.float32], NDArray[np.float32]]:
        if self.uv_count == 0:
            zero = np.zeros(2, dtype=np.float32)
            return zero, zero
        return self.uvs.min(axis=0), self.uvs.max(axis=0)


@dataclass
class TextureData:
    """Unified RGBA/RGB texture buffer."""

    pixels: NDArray[np.uint8]
    name: str = "texture"
    source_path: Optional[Path] = None

    @property
    def height(self) -> int:
        return int(self.pixels.shape[0])

    @property
    def width(self) -> int:
        return int(self.pixels.shape[1])

    @property
    def channels(self) -> int:
        return int(self.pixels.shape[2]) if self.pixels.ndim == 3 else 1


@dataclass
class MaterialData:
    """Unified MakeHuman / SL material description."""

    name: str
    diffuse_texture: Optional[Path] = None
    normal_texture: Optional[Path] = None
    specular_texture: Optional[Path] = None
    diffuse_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    roughness: float = 0.5
    properties: Dict[str, str] = field(default_factory=dict)


@dataclass
class BoneNode:
    """Single bone node in a skeleton hierarchy."""

    name: str
    parent: Optional[str] = None
    head: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    tail: Tuple[float, float, float] = (0.0, 0.1, 0.0)


@dataclass
class SkeletonData:
    """Skeleton hierarchy and rest-pose definition."""

    name: str
    bones: Dict[str, BoneNode] = field(default_factory=dict)
    root_bone: Optional[str] = None


@dataclass
class WeightData:
    """Per-vertex skinning weights referencing bone names."""

    bone_names: List[str]
    vertex_bone_indices: NDArray[np.int32]
    vertex_bone_weights: NDArray[np.float32]


@dataclass
class MorphTargetData:
    """Vertex delta morph target."""

    name: str
    vertex_deltas: NDArray[np.float32]
    default_weight: float = 0.0
