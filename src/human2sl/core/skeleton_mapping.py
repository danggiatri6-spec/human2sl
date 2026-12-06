"""MakeHuman to Second Life Bento Skeleton mapping table and verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from human2sl.core.skeleton_engine import BentoSkeleton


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


# Verified MakeHuman default.mhskel -> SL Bento bone table: (mh_bones_tuple, method, confidence)
_MH_TO_SL_TABLE: Dict[str, Tuple[Tuple[str, ...], str, float]] = {
    # Torso & Spine
    "mPelvis": (("root",), "direct_name", 0.95),
    "mSpine1": (("spine05",), "anatomical_position", 0.85),
    "mSpine2": (("spine04",), "anatomical_position", 0.85),
    "mTorso": (("spine03",), "anatomical_position", 0.90),
    "mSpine3": (("spine02",), "anatomical_position", 0.85),
    "mSpine4": (("spine01",), "anatomical_position", 0.85),
    "mChest": (("spine01",), "anatomical_position", 0.90),
    "mNeck": (("neck01",), "direct_name", 0.92),
    "mHead": (("head",), "direct_name", 0.95),
    "mSkull": (("head",), "anatomical_position", 0.75),
    "mEyeLeft": (("eye.L",), "direct_name", 0.95),
    "mEyeRight": (("eye.R",), "direct_name", 0.95),
    # Arms
    "mCollarLeft": (("clavicle.L",), "direct_name", 0.92),
    "mCollarRight": (("clavicle.R",), "direct_name", 0.92),
    "mShoulderLeft": (("upperarm01.L",), "direct_name", 0.95),
    "mShoulderRight": (("upperarm01.R",), "direct_name", 0.95),
    "mElbowLeft": (("lowerarm01.L",), "direct_name", 0.95),
    "mElbowRight": (("lowerarm01.R",), "direct_name", 0.95),
    "mWristLeft": (("wrist.L",), "direct_name", 0.95),
    "mWristRight": (("wrist.R",), "direct_name", 0.95),
    # Legs & Feet
    "mHipLeft": (("thigh01.L",), "direct_name", 0.95),
    "mHipRight": (("thigh01.R",), "direct_name", 0.95),
    "mKneeLeft": (("shin01.L",), "direct_name", 0.95),
    "mKneeRight": (("shin01.R",), "direct_name", 0.95),
    "mAnkleLeft": (("foot.L",), "direct_name", 0.92),
    "mAnkleRight": (("foot.R",), "direct_name", 0.92),
    "mFootLeft": (("foot.L", "toe1-1.L"), "multi_source", 0.85),
    "mFootRight": (("foot.R", "toe1-1.R"), "multi_source", 0.85),
    "mToeLeft": (("toe1-1.L",), "anatomical_position", 0.85),
    "mToeRight": (("toe1-1.R",), "anatomical_position", 0.85),
    # Face / Jaw / Tongue
    "mFaceRoot": (("head",), "anatomical_position", 0.75),
    "mFaceJaw": (("jaw",), "direct_name", 0.90),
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
                "direct_name",
                0.92,
            )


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
