"""Skeleton Engine: complete Second Life Bento Skeleton (133 bones) & MakeHuman rig loader."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.coordinate_engine import CoordinateSystem, Transform3D
from human2sl.core.models import MeshData, SkeletonData
from human2sl.logging_config import AssetLoadError, ValidationError
from human2sl.specs.sl_spec import SL_BASE_BONES


def _euler_xyz_deg_to_mat3(rot_deg: Tuple[float, float, float]) -> NDArray[np.float32]:
    """Convert Euler XYZ rotation (degrees) to 3x3 rotation matrix."""
    rx, ry, rz = np.radians(rot_deg)
    cx, sx = float(np.cos(rx)), float(np.sin(rx))
    cy, sy = float(np.cos(ry)), float(np.sin(ry))
    cz, sz = float(np.cos(rz)), float(np.sin(rz))

    rx_m = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    ry_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz_m = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (rz_m @ ry_m @ rx_m).astype(np.float32)


def _make_mat4(pos: Tuple[float, float, float], rot_deg: Tuple[float, float, float]) -> NDArray[np.float32]:
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = _euler_xyz_deg_to_mat3(rot_deg)
    mat[:3, 3] = np.asarray(pos, dtype=np.float32)
    return mat


def _parse_vec3(raw: str, default: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Tuple[float, float, float]:
    parts = raw.strip().split()
    if len(parts) < 3:
        return default
    return (float(parts[0]), float(parts[1]), float(parts[2]))


@dataclass
class BentoBone:
    """Complete bone node supporting local/global transforms, limits, and mapping provenance."""

    name: str
    parent: Optional[str] = None
    children: List[str] = field(default_factory=list)
    bind_position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    bind_rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    pivot: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    end: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    local_transform: NDArray[np.float32] = field(default_factory=lambda: np.eye(4, dtype=np.float32))
    global_transform: NDArray[np.float32] = field(default_factory=lambda: np.eye(4, dtype=np.float32))
    joint_limits: Optional[Dict[str, Tuple[float, float]]] = None
    group: str = ""
    support: str = "base"
    aliases: List[str] = field(default_factory=list)
    source: str = ""
    confidence: float = 1.0
    mapped_source_bone: Optional[str] = None
    mapping_status: str = "unmapped"

    @property
    def world_position(self) -> Tuple[float, float, float]:
        p = self.global_transform[:3, 3]
        return (float(p[0]), float(p[1]), float(p[2]))


@dataclass
class BentoSkeleton:
    """Full hierarchical skeleton with local/global matrices and JSON serialization."""

    name: str
    version: str
    coordinate_system: CoordinateSystem
    bones: Dict[str, BentoBone] = field(default_factory=dict)
    root_bone: Optional[str] = None
    collision_volumes: List[str] = field(default_factory=list)

    @property
    def bone_count(self) -> int:
        return len(self.bones)

    def get_bone(self, name: str) -> BentoBone:
        if name not in self.bones:
            raise ValidationError(f"Bone '{name}' not found in skeleton '{self.name}'")
        return self.bones[name]

    def traverse_preorder(self) -> List[BentoBone]:
        """Traverse skeleton in parent-before-child preorder."""
        if not self.root_bone or self.root_bone not in self.bones:
            return list(self.bones.values())
        order: List[BentoBone] = []
        visited = set()

        def _visit(bname: str) -> None:
            if bname in visited:
                raise ValidationError(f"Cycle detected at bone '{bname}'")
            visited.add(bname)
            bone = self.bones[bname]
            order.append(bone)
            for ch in bone.children:
                _visit(ch)

        _visit(self.root_bone)
        return order

    def validate_hierarchy(self) -> None:
        """Verify root existence, parent-child consistency, and absence of cycles."""
        if not self.bones:
            raise ValidationError("Skeleton has no bones.")
        if not self.root_bone or self.root_bone not in self.bones:
            raise ValidationError(f"Invalid root bone: {self.root_bone}")

        for bname, bone in self.bones.items():
            if bone.parent is not None:
                if bone.parent not in self.bones:
                    raise ValidationError(f"Bone '{bname}' references missing parent '{bone.parent}'")
                if bname not in self.bones[bone.parent].children:
                    raise ValidationError(f"Parent '{bone.parent}' missing child '{bname}'")
            for ch in bone.children:
                if ch not in self.bones:
                    raise ValidationError(f"Bone '{bname}' references missing child '{ch}'")

        ordered = self.traverse_preorder()
        if len(ordered) != len(self.bones):
            raise ValidationError(
                f"Disconnected bones detected: traversed {len(ordered)} of {len(self.bones)}"
            )

    def recompute_global_transforms(self) -> None:
        """Recompute all global_transform matrices from local_transform in preorder."""
        for bone in self.traverse_preorder():
            if bone.parent is None:
                bone.global_transform = bone.local_transform.copy()
            else:
                p_mat = self.bones[bone.parent].global_transform
                bone.global_transform = (p_mat @ bone.local_transform).astype(np.float32)

    def to_json(self, path: str | Path) -> Path:
        """Serialize BentoSkeleton to JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "version": self.version,
            "coordinate_system": self.coordinate_system.value,
            "root_bone": self.root_bone,
            "collision_volumes": self.collision_volumes,
            "bones": {
                k: {
                    "name": b.name,
                    "parent": b.parent,
                    "children": b.children,
                    "bind_position": list(b.bind_position),
                    "bind_rotation": list(b.bind_rotation),
                    "pivot": list(b.pivot),
                    "end": list(b.end),
                    "scale": list(b.scale),
                    "local_transform": b.local_transform.tolist(),
                    "global_transform": b.global_transform.tolist(),
                    "joint_limits": b.joint_limits,
                    "group": b.group,
                    "support": b.support,
                    "aliases": b.aliases,
                    "source": b.source,
                    "confidence": b.confidence,
                    "mapped_source_bone": b.mapped_source_bone,
                    "mapping_status": b.mapping_status,
                }
                for k, b in self.bones.items()
            },
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_json(cls, path: str | Path) -> BentoSkeleton:
        """Load BentoSkeleton from JSON."""
        in_path = Path(path)
        if not in_path.is_file():
            raise AssetLoadError(f"Skeleton JSON not found: {in_path}")
        data = json.loads(in_path.read_text(encoding="utf-8"))
        bones: Dict[str, BentoBone] = {}
        for k, bd in data["bones"].items():
            bones[k] = BentoBone(
                name=bd["name"],
                parent=bd["parent"],
                children=list(bd["children"]),
                bind_position=tuple(bd["bind_position"]),
                bind_rotation=tuple(bd["bind_rotation"]),
                pivot=tuple(bd["pivot"]),
                end=tuple(bd["end"]),
                scale=tuple(bd["scale"]),
                local_transform=np.asarray(bd["local_transform"], dtype=np.float32),
                global_transform=np.asarray(bd["global_transform"], dtype=np.float32),
                joint_limits=bd.get("joint_limits"),
                group=bd.get("group", ""),
                support=bd.get("support", "base"),
                aliases=list(bd.get("aliases", [])),
                source=bd.get("source", ""),
                confidence=float(bd.get("confidence", 1.0)),
                mapped_source_bone=bd.get("mapped_source_bone"),
                mapping_status=bd.get("mapping_status", "unmapped"),
            )
        skel = cls(
            name=data["name"],
            version=data["version"],
            coordinate_system=CoordinateSystem(data["coordinate_system"]),
            bones=bones,
            root_bone=data["root_bone"],
            collision_volumes=list(data.get("collision_volumes", [])),
        )
        skel.validate_hierarchy()
        return skel


def load_sl_bento_skeleton(
    skeleton_xml_path: str | Path = "assets/reference/sl_avatar/avatar_skeleton.xml",
    lad_xml_path: Optional[str | Path] = None,
) -> BentoSkeleton:
    """Parse official Linden Lab avatar_skeleton.xml (133 bones + 26 collision volumes)."""
    xml_path = Path(skeleton_xml_path)
    if not xml_path.is_file():
        raise AssetLoadError(f"Official SL avatar_skeleton.xml not found: {xml_path}")

    root = ET.parse(xml_path).getroot()
    version = root.attrib.get("version", "2.0")
    bones: Dict[str, BentoBone] = {}
    collision_volumes: List[str] = []
    root_bone_name: Optional[str] = None

    def _walk(elem: ET.Element, parent_name: Optional[str]) -> None:
        nonlocal root_bone_name
        for child in elem:
            if child.tag == "collision_volume":
                cv_name = child.attrib.get("name", "")
                if cv_name:
                    collision_volumes.append(cv_name)
                continue
            if child.tag != "bone":
                continue
            bname = child.attrib["name"]
            if parent_name is None and root_bone_name is None:
                root_bone_name = bname
            pos = _parse_vec3(child.attrib.get("pos", "0 0 0"))
            rot = _parse_vec3(child.attrib.get("rot", "0 0 0"))
            pivot = _parse_vec3(child.attrib.get("pivot", "0 0 0"))
            end = _parse_vec3(child.attrib.get("end", "0 0 0"))
            scale = _parse_vec3(child.attrib.get("scale", "1 1 1"), (1.0, 1.0, 1.0))
            aliases = child.attrib.get("aliases", "").split()

            bone = BentoBone(
                name=bname,
                parent=parent_name,
                children=[],
                bind_position=pos,
                bind_rotation=rot,
                pivot=pivot,
                end=end,
                scale=scale,
                local_transform=_make_mat4(pos, rot),
                group=child.attrib.get("group", ""),
                support=child.attrib.get("support", "base"),
                aliases=aliases,
                source="sl_avatar_skeleton_xml",
                confidence=1.0,
            )
            bones[bname] = bone
            if parent_name is not None:
                bones[parent_name].children.append(bname)
            _walk(child, bname)

    _walk(root, None)
    skel = BentoSkeleton(
        name="sl_bento_skeleton",
        version=version,
        coordinate_system=CoordinateSystem.SL_Z_UP,
        bones=bones,
        root_bone=root_bone_name,
        collision_volumes=collision_volumes,
    )
    skel.validate_hierarchy()
    skel.recompute_global_transforms()
    return skel


def load_makehuman_skeleton(
    mhskel_path: str | Path,
    base_mesh: MeshData,
) -> BentoSkeleton:
    """Parse MakeHuman .mhskel rig and compute exact 3D joint positions from base_mesh."""
    mpath = Path(mhskel_path)
    if not mpath.is_file():
        raise AssetLoadError(f"MakeHuman .mhskel not found: {mpath}")

    raw = json.loads(mpath.read_text(encoding="utf-8"))
    raw_bones = raw.get("bones", {})
    raw_joints = raw.get("joints", {})

    def _joint_pos(j_name: str) -> NDArray[np.float32]:
        v_ids = raw_joints.get(j_name, [])
        if not v_ids:
            return np.zeros(3, dtype=np.float32)
        valid_ids = [int(i) for i in v_ids if 0 <= int(i) < base_mesh.vertex_count]
        if not valid_ids:
            return np.zeros(3, dtype=np.float32)
        return base_mesh.positions[valid_ids].mean(axis=0).astype(np.float32)

    world_heads: Dict[str, NDArray[np.float32]] = {}
    world_tails: Dict[str, NDArray[np.float32]] = {}
    for bname, binfo in raw_bones.items():
        world_heads[bname] = _joint_pos(binfo.get("head", ""))
        world_tails[bname] = _joint_pos(binfo.get("tail", ""))

    bones: Dict[str, BentoBone] = {}
    root_name: Optional[str] = None
    for bname, binfo in raw_bones.items():
        parent = binfo.get("parent")
        if parent is None and root_name is None:
            root_name = bname
        wh = world_heads[bname]
        wt = world_tails[bname]
        local_pos = wh if parent is None else (wh - world_heads[parent])
        pos_t = (float(local_pos[0]), float(local_pos[1]), float(local_pos[2]))
        end_v = wt - wh
        end_t = (float(end_v[0]), float(end_v[1]), float(end_v[2]))

        bones[bname] = BentoBone(
            name=bname,
            parent=parent,
            children=[],
            bind_position=pos_t,
            end=end_t,
            local_transform=_make_mat4(pos_t, (0.0, 0.0, 0.0)),
            source="makehuman_mhskel",
            confidence=1.0,
        )

    for bname, bone in bones.items():
        if bone.parent is not None and bone.parent in bones:
            bones[bone.parent].children.append(bname)

    skel = BentoSkeleton(
        name=raw.get("name", mpath.stem),
        version=str(raw.get("version", "1.0")),
        coordinate_system=CoordinateSystem.MAKEHUMAN_Y_UP,
        bones=bones,
        root_bone=root_name,
    )
    skel.validate_hierarchy()
    skel.recompute_global_transforms()
    return skel


def convert_skeleton_coordinate_system(
    skeleton: BentoSkeleton,
    transform: Transform3D,
) -> BentoSkeleton:
    """Convert all bone world positions via Transform3D and recompute local/global matrices."""
    new_bones: Dict[str, BentoBone] = {}
    world_pos: Dict[str, NDArray[np.float32]] = {}

    for bname, b in skeleton.bones.items():
        wp = transform.apply(np.array([b.world_position], dtype=np.float32))[0]
        world_pos[bname] = wp

    for bname, b in skeleton.bones.items():
        lpos = world_pos[bname] if b.parent is None else (world_pos[bname] - world_pos[b.parent])
        pos_t = (float(lpos[0]), float(lpos[1]), float(lpos[2]))
        new_bones[bname] = BentoBone(
            name=b.name,
            parent=b.parent,
            children=list(b.children),
            bind_position=pos_t,
            bind_rotation=b.bind_rotation,
            pivot=b.pivot,
            end=b.end,
            scale=b.scale,
            local_transform=_make_mat4(pos_t, b.bind_rotation),
            joint_limits=b.joint_limits,
            group=b.group,
            support=b.support,
            aliases=list(b.aliases),
            source=b.source,
            confidence=b.confidence,
            mapped_source_bone=b.mapped_source_bone,
            mapping_status=b.mapping_status,
        )

    converted = BentoSkeleton(
        name=f"{skeleton.name}_converted",
        version=skeleton.version,
        coordinate_system=transform.target_system,
        bones=new_bones,
        root_bone=skeleton.root_bone,
        collision_volumes=list(skeleton.collision_volumes),
    )
    converted.validate_hierarchy()
    converted.recompute_global_transforms()
    return converted


def validate_skeleton_for_sl(skeleton: SkeletonData | BentoSkeleton) -> List[str]:
    """Check skeleton compatibility against Second Life base bone names."""
    issues: List[str] = []
    if not skeleton.bones:
        issues.append("Skeleton contains no bones.")
        return issues

    missing_base = [b for b in SL_BASE_BONES if b not in skeleton.bones]
    if missing_base:
        issues.append(f"Missing SL base bones: {', '.join(missing_base)}")

    return issues
