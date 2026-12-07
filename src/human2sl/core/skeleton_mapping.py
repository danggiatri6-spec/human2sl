"""MakeHuman to Second Life Bento Skeleton mapping table and verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
from typing import Dict, List, Optional, Tuple

import numpy as np

from human2sl.core.skeleton_engine import (
    BentoSkeleton,
    _mat3_to_euler_xyz_deg,
    _rotation_only,
)


@dataclass(frozen=True)
class BoneMappingEntry:
    """Single MakeHuman -> SL Bento bone correspondence record."""

    sl_bone: str
    mh_source_bones: Tuple[str, ...]
    mapping_method: str       # 'alias_match' | 'anatomical_position' | 'multi_source' | 'unmappable'
    confidence: float         # [0.0, 1.0]
    position_error_m: float
    rotation_diff_deg: float
    needs_manual_calibration: bool
    sl_group: str = ""
    notes: str = ""
    source_reuse: bool = False


@dataclass
class SkeletonMappingResult:
    """Complete mapping result across all 133 SL Bento bones."""

    sl_skeleton: BentoSkeleton
    mh_skeleton: BentoSkeleton
    entries: Dict[str, BoneMappingEntry] = field(default_factory=dict)
    mapped_count: int = 0
    unmapped_count: int = 0
    unmapped_bones: List[str] = field(default_factory=list)
    mean_position_error_m: float = 0.0
    max_position_error_m: float = 0.0
    mean_confidence: float = 0.0
    arm_alignment_degrees: Dict[str, float] = field(default_factory=dict)


# Verified MakeHuman default.mhskel -> SL Bento bone table: (mh_bones_tuple, method, confidence)
_MH_TO_SL_TABLE: Dict[str, Tuple[Tuple[str, ...], str, float]] = {
    # Torso & Spine
    "mPelvis": (("root", "pelvis.L", "pelvis.R"), "multi_source", 0.90),
    "mSpine1": (("spine05",), "anatomical_position", 0.85),
    "mSpine2": (("spine04",), "anatomical_position", 0.85),
    "mTorso": (("spine03",), "anatomical_position", 0.90),
    "mSpine3": (("spine02",), "anatomical_position", 0.85),
    "mSpine4": (("spine01",), "anatomical_position", 0.85),
    "mChest": (("spine01",), "anatomical_position", 0.90),
    "mNeck": (("neck01",), "alias_match", 0.92),
    "mHead": (("head",), "alias_match", 0.95),
    "mSkull": (("head",), "anatomical_position", 0.75),
    "mEyeLeft": (("eye.L",), "alias_match", 0.95),
    "mEyeRight": (("eye.R",), "alias_match", 0.95),
    # Arms
    "mCollarLeft": (("clavicle.L",), "alias_match", 0.92),
    "mCollarRight": (("clavicle.R",), "alias_match", 0.92),
    "mShoulderLeft": (("upperarm01.L",), "alias_match", 0.95),
    "mShoulderRight": (("upperarm01.R",), "alias_match", 0.95),
    "mElbowLeft": (("lowerarm01.L",), "alias_match", 0.95),
    "mElbowRight": (("lowerarm01.R",), "alias_match", 0.95),
    "mWristLeft": (("wrist.L",), "alias_match", 0.95),
    "mWristRight": (("wrist.R",), "alias_match", 0.95),
    # Legs & Feet
    "mHipLeft": (("upperleg01.L", "upperleg02.L", "pelvis.L"), "multi_source", 0.90),
    "mHipRight": (("upperleg01.R", "upperleg02.R", "pelvis.R"), "multi_source", 0.90),
    "mKneeLeft": (("upperleg02.L", "lowerleg01.L", "lowerleg02.L", "foot.L"), "multi_source", 0.90),
    "mKneeRight": (("upperleg02.R", "lowerleg01.R", "lowerleg02.R", "foot.R"), "multi_source", 0.90),
    "mAnkleLeft": (("lowerleg02.L", "foot.L"), "multi_source", 0.90),
    "mAnkleRight": (("lowerleg02.R", "foot.R"), "multi_source", 0.90),
    "mFootLeft": (("foot.L", "toe1-1.L", "toe1-2.L", "toe2-1.L", "toe2-2.L", "toe2-3.L", "toe3-1.L", "toe3-2.L", "toe3-3.L", "toe4-1.L", "toe4-2.L", "toe4-3.L", "toe5-1.L", "toe5-2.L", "toe5-3.L"), "multi_source", 0.85),
    "mFootRight": (("foot.R", "toe1-1.R", "toe1-2.R", "toe2-1.R", "toe2-2.R", "toe2-3.R", "toe3-1.R", "toe3-2.R", "toe3-3.R", "toe4-1.R", "toe4-2.R", "toe4-3.R", "toe5-1.R", "toe5-2.R", "toe5-3.R"), "multi_source", 0.85),
    "mToeLeft": (("toe1-1.L", "toe1-2.L", "toe2-1.L", "toe2-2.L", "toe2-3.L", "toe3-1.L", "toe3-2.L", "toe3-3.L", "toe4-1.L", "toe4-2.L", "toe4-3.L", "toe5-1.L", "toe5-2.L", "toe5-3.L"), "multi_source", 0.85),
    "mToeRight": (("toe1-1.R", "toe1-2.R", "toe2-1.R", "toe2-2.R", "toe2-3.R", "toe3-1.R", "toe3-2.R", "toe3-3.R", "toe4-1.R", "toe4-2.R", "toe4-3.R", "toe5-1.R", "toe5-2.R", "toe5-3.R"), "multi_source", 0.85),
    # Face / Jaw / Tongue
    "mFaceRoot": (("head",), "anatomical_position", 0.75),
    "mFaceJaw": (("jaw",), "alias_match", 0.90),
    "mFaceChin": (("jaw",), "anatomical_position", 0.70),
    "mFaceTongueBase": (("tongue00",), "anatomical_position", 0.85),
    "mFaceTongueTip": (("tongue03",), "anatomical_position", 0.85),
    "mFaceEyeAltLeft": (("eye.L",), "anatomical_position", 0.85),
    "mFaceEyeAltRight": (("eye.R",), "anatomical_position", 0.85),
    "mFaceLipLowerCenter": (("orbicularis04.L", "orbicularis04.R"), "multi_source", 0.70),
    "mFaceLipUpperCenter": (("orbicularis03.L", "orbicularis03.R"), "multi_source", 0.70),
}

# Bento Hand Finger Mapping (5 fingers x 3 joints x L/R = 30 bones)
_FINGER_PAIRS = [
    ("Thumb", "finger1"),
    ("Index", "finger2"),
    ("Middle", "finger3"),
    ("Ring", "finger4"),
    ("Pinky", "finger5"),
]
for _sl_f, _mh_f in _FINGER_PAIRS:
    for _j in (1, 2, 3):
        for _sl_s, _mh_s in (("Left", "L"), ("Right", "R")):
            _MH_TO_SL_TABLE[f"mHand{_sl_f}{_j}{_sl_s}"] = (
                (f"{_mh_f}-{_j}.{_mh_s}",),
                "alias_match",
                0.92,
            )


def _rotation_between_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the minimal proper rotation taking source direction onto target."""
    a = np.asarray(source, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        raise ValueError("Cannot align a zero-length bone direction.")
    a /= na
    b /= nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-10:
        basis = np.eye(3)[int(np.argmin(np.abs(a)))]
        axis = np.cross(a, basis)
        axis /= np.linalg.norm(axis)
        return (2.0 * np.outer(axis, axis) - np.eye(3)).astype(np.float64)
    v = np.cross(a, b)
    skew = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3) + skew + (skew @ skew) / (1.0 + dot)


def align_makehuman_arms_to_sl_t_pose(
    makehuman_skeleton: BentoSkeleton,
    sl_skeleton: BentoSkeleton,
) -> Tuple[BentoSkeleton, Dict[str, float]]:
    """Return a copied MakeHuman skeleton with both arm/hand subtrees T-pose aligned.

    The source shoulder-to-wrist direction is rotated onto the corresponding
    SL shoulder-to-wrist direction. Each rotation is applied to the complete
    upper-arm descendant subtree about the shoulder joint, preserving all
    internal bone lengths and finger-chain relationships.
    """
    if makehuman_skeleton.coordinate_system != sl_skeleton.coordinate_system:
        raise ValueError("MakeHuman and SL skeletons must use the same coordinate system.")
    source = copy.deepcopy(makehuman_skeleton)
    source.validate_hierarchy()
    sl_skeleton.validate_hierarchy()
    source.recompute_global_transforms()

    side_specs = (
        ("Left", "upperarm01.L", "wrist.L", "mShoulderLeft", "mWristLeft"),
        ("Right", "upperarm01.R", "wrist.R", "mShoulderRight", "mWristRight"),
    )
    applied: Dict[str, float] = {}

    for side, root_name, wrist_name, sl_shoulder_name, sl_wrist_name in side_specs:
        required = (root_name, wrist_name)
        if any(name not in source.bones for name in required):
            raise ValueError(f"MakeHuman skeleton is missing {side} arm bones: {required}")
        if sl_shoulder_name not in sl_skeleton.bones or sl_wrist_name not in sl_skeleton.bones:
            raise ValueError(f"SL skeleton is missing {side} shoulder/wrist landmarks.")

        src_start = np.asarray(source.bones[root_name].world_position, dtype=np.float64)
        src_end = np.asarray(source.bones[wrist_name].world_position, dtype=np.float64)
        dst_start = np.asarray(sl_skeleton.bones[sl_shoulder_name].world_position, dtype=np.float64)
        dst_end = np.asarray(sl_skeleton.bones[sl_wrist_name].world_position, dtype=np.float64)
        rotation = _rotation_between_vectors(src_end - src_start, dst_end - dst_start)
        pivot = src_start
        world_rotation = np.eye(4, dtype=np.float64)
        world_rotation[:3, :3] = rotation
        world_rotation[:3, 3] = pivot - rotation @ pivot

        subtree: List[str] = []
        stack = [root_name]
        while stack:
            current = stack.pop()
            if current in subtree:
                raise ValueError(f"Cycle detected while aligning {side} arm subtree at '{current}'.")
            subtree.append(current)
            stack.extend(reversed(source.bones[current].children))

        old_globals = {
            name: source.bones[name].global_transform.astype(np.float64).copy()
            for name in subtree
        }
        for name in subtree:
            source.bones[name].global_transform = (
                world_rotation @ old_globals[name]
            ).astype(np.float32)

        applied[side] = float(np.degrees(np.arccos(np.clip(
            np.dot((src_end - src_start) / np.linalg.norm(src_end - src_start),
                   (dst_end - dst_start) / np.linalg.norm(dst_end - dst_start)),
            -1.0, 1.0
        ))))

        # Rebuild locals for the complete hierarchy after the world-space edit.
        for bone in source.traverse_preorder():
            global_matrix = bone.global_transform.astype(np.float64)
            if bone.parent is None:
                local = global_matrix
            else:
                parent_global = source.bones[bone.parent].global_transform.astype(np.float64)
                local = np.linalg.solve(parent_global, global_matrix)
            bone.local_transform = local.astype(np.float32)
            bone.bind_position = tuple(float(v) for v in local[:3, 3])
            bone.bind_rotation = _mat3_to_euler_xyz_deg(_rotation_only(local[:3, :3]))

    source.recompute_global_transforms()
    return source, applied


def prepare_makehuman_to_sl_rig(
    makehuman_skeleton: BentoSkeleton,
    sl_skeleton: BentoSkeleton,
) -> SkeletonMappingResult:
    """Align MakeHuman arm/hand chains to SL T-pose, then build the Bento mapping.

    The SL skeleton is annotated with mapping provenance and returned in the
    result. The MakeHuman input remains untouched. The returned aligned source
    rig is the one used for positional/rotational mapping diagnostics.
    """
    aligned_source, arm_angles = align_makehuman_arms_to_sl_t_pose(
        makehuman_skeleton, sl_skeleton
    )
    result = map_makehuman_to_sl_skeleton(aligned_source, sl_skeleton)
    result.arm_alignment_degrees = dict(arm_angles)
    return result


def _rotation_error_degrees(source_global: np.ndarray, target_global: np.ndarray) -> float:
    """Return geodesic angular distance between two global bone orientations."""
    def proper_rotation(matrix: np.ndarray) -> np.ndarray:
        u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
        r = u @ vt
        if np.linalg.det(r) < 0:
            u[:, -1] *= -1
            r = u @ vt
        return r

    rs = proper_rotation(source_global[:3, :3])
    rt = proper_rotation(target_global[:3, :3])
    relative = rt.T @ rs
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def map_makehuman_to_sl_skeleton(
    mh_skeleton: BentoSkeleton,
    sl_skeleton: BentoSkeleton,
) -> SkeletonMappingResult:
    """Map MakeHuman bones onto all SL Bento bones, explicitly marking unmappable bones."""
    entries: Dict[str, BoneMappingEntry] = {}
    unmapped_bones: List[str] = []
    pos_errors: List[float] = []
    confidences: List[float] = []

    for sl_name, sl_bone in sl_skeleton.bones.items():
        spec = _MH_TO_SL_TABLE.get(sl_name)
        if spec is None or not all(m in mh_skeleton.bones for m in spec[0]):
            unmapped_bones.append(sl_name)
            entries[sl_name] = BoneMappingEntry(
                sl_bone=sl_name,
                mh_source_bones=(),
                mapping_method="unmappable",
                confidence=0.0,
                position_error_m=0.0,
                rotation_diff_deg=0.0,
                needs_manual_calibration=True,
                sl_group=sl_bone.group,
                notes="No reliable MakeHuman equivalent (creature/extended facial bone)",
            )
            sl_bone.mapped_source_bone = None
            sl_bone.mapping_status = "unmappable"
            sl_bone.confidence = 0.0
            continue

        mh_names, method, conf = spec
        mh_pts = np.array([mh_skeleton.bones[m].world_position for m in mh_names], dtype=np.float32)
        mh_pos = mh_pts.mean(axis=0)
        sl_pos = np.array(sl_bone.world_position, dtype=np.float32)
        pos_err = float(np.linalg.norm(mh_pos - sl_pos))

        source_rotation = np.eye(4, dtype=np.float32)
        source_rotation[:3, :3] = mh_skeleton.bones[mh_names[0]].global_transform[:3, :3]
        rot_diff = _rotation_error_degrees(source_rotation, sl_bone.global_transform)
        needs_cal = pos_err > 0.08 or conf < 0.80

        reuse_count = sum(
            1 for other in _MH_TO_SL_TABLE.values()
            if any(source in mh_names for source in other[0])
        )
        mapping_notes = (
            f"Source reuse detected ({reuse_count} SL targets reference at least one "
            "of these MakeHuman bones); do not treat this as a one-to-one weight map."
            if reuse_count > 1 else ""
        )
        entries[sl_name] = BoneMappingEntry(
            sl_bone=sl_name,
            mh_source_bones=mh_names,
            mapping_method=method,
            confidence=conf,
            position_error_m=pos_err,
            rotation_diff_deg=rot_diff,
            needs_manual_calibration=needs_cal,
            sl_group=sl_bone.group,
            notes=mapping_notes,
            source_reuse=reuse_count > 1,
        )
        sl_bone.mapped_source_bone = "+".join(mh_names)
        sl_bone.mapping_status = method
        sl_bone.confidence = conf
        pos_errors.append(pos_err)
        confidences.append(conf)

    mapped_cnt = len(sl_skeleton.bones) - len(unmapped_bones)
    return SkeletonMappingResult(
        sl_skeleton=sl_skeleton,
        mh_skeleton=mh_skeleton,
        entries=entries,
        mapped_count=mapped_cnt,
        unmapped_count=len(unmapped_bones),
        unmapped_bones=unmapped_bones,
        mean_position_error_m=float(np.mean(pos_errors)) if pos_errors else 0.0,
        max_position_error_m=float(np.max(pos_errors)) if pos_errors else 0.0,
        mean_confidence=float(np.mean(confidences)) if confidences else 0.0,
    )
