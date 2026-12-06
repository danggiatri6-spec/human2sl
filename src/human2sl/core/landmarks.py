"""Anatomical Landmark System for Head, Upper, and Lower avatar regions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.models import MeshData
from human2sl.logging_config import ValidationError

HEAD_LANDMARKS: Tuple[str, ...] = (
    "crown",
    "forehead",
    "left_eye_center",
    "right_eye_center",
    "nose_bridge",
    "nose_tip",
    "left_nostril",
    "right_nostril",
    "mouth_center",
    "left_mouth_corner",
    "right_mouth_corner",
    "chin",
    "left_ear",
    "right_ear",
    "neck_center",
)

UPPER_LANDMARKS: Tuple[str, ...] = (
    "neck",
    "left_shoulder",
    "right_shoulder",
    "left_armpit",
    "right_armpit",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "chest_center",
    "waist_center",
)

LOWER_LANDMARKS: Tuple[str, ...] = (
    "waist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_foot",
    "right_foot",
)


@dataclass(frozen=True)
class LandmarkPoint:
    """Single 3D anatomical landmark with provenance and confidence."""

    name: str
    position: NDArray[np.float32]  # (3,)
    region: str
    source: str                    # 'geometric' | 'manual'
    confidence: float              # [0.0, 1.0]
    coordinate_system: CoordinateSystem


@dataclass
class LandmarkSet:
    """Collection of landmarks for an avatar region."""

    region: str
    coordinate_system: CoordinateSystem
    source: str
    points: Dict[str, LandmarkPoint] = field(default_factory=dict)
    unreliable_landmarks: List[str] = field(default_factory=list)

    def get_paired_arrays(
        self,
        other: LandmarkSet,
        names: Optional[Tuple[str, ...]] = None,
        min_confidence: float = 0.0,
    ) -> Tuple[List[str], NDArray[np.float32], NDArray[np.float32]]:
        """Return (matched_names, pts_self, pts_other) for shared landmarks."""
        keys = names if names is not None else tuple(self.points.keys())
        matched: List[str] = []
        a_list: List[NDArray[np.float32]] = []
        b_list: List[NDArray[np.float32]] = []
        for k in keys:
            if k in self.points and k in other.points:
                p1, p2 = self.points[k], other.points[k]
                if p1.confidence >= min_confidence and p2.confidence >= min_confidence:
                    matched.append(k)
                    a_list.append(p1.position)
                    b_list.append(p2.position)
        if not matched:
            return [], np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
        return matched, np.vstack(a_list).astype(np.float32), np.vstack(b_list).astype(np.float32)


def extract_geometric_landmarks(
    mesh: MeshData,
    region: str,
    coord_sys: CoordinateSystem = CoordinateSystem.SL_Z_UP,
) -> LandmarkSet:
    """Extract verifiable geometric landmarks in SL Z-up (+X forward, +Y left) space.

    Joints/features that cannot be reliably detected from pure geometry are listed
    in `unreliable_landmarks` instead of being fabricated.
    """
    if coord_sys != CoordinateSystem.SL_Z_UP:
        raise ValidationError("Geometric landmark extraction expects SL_Z_UP orientation.")
    if mesh.vertex_count < 8:
        raise ValidationError(f"Mesh '{mesh.name}' has too few vertices for landmark extraction.")

    pos = mesh.positions
    bmin, bmax = mesh.bounding_box()
    dz = float(bmax[2] - bmin[2])
    dy = float(bmax[1] - bmin[1])
    dx = float(bmax[0] - bmin[0])
    lset = LandmarkSet(region=region, coordinate_system=coord_sys, source="geometric")

    def _add(name: str, pt: NDArray[np.float32], conf: float) -> None:
        lset.points[name] = LandmarkPoint(
            name=name,
            position=np.asarray(pt, dtype=np.float32),
            region=region,
            source="geometric",
            confidence=conf,
            coordinate_system=coord_sys,
        )

    if region == "head":
        _add("crown", pos[int(np.argmax(pos[:, 2]))], 0.95)
        _add("left_ear", pos[int(np.argmax(pos[:, 1]))], 0.85)
        _add("right_ear", pos[int(np.argmin(pos[:, 1]))], 0.85)

        neck_band = pos[pos[:, 2] <= bmin[2] + 0.10 * dz]
        _add("neck_center", neck_band.mean(axis=0) if len(neck_band) else pos[int(np.argmin(pos[:, 2]))], 0.90)

        cx = float(0.5 * (bmin[0] + bmax[0]))
        chin_cand = pos[(pos[:, 2] <= bmin[2] + 0.30 * dz) & (pos[:, 0] > cx)]
        _add("chin", chin_cand[int(np.argmax(chin_cand[:, 0]))] if len(chin_cand) else pos[int(np.argmin(pos[:, 2]))], 0.85)

        mid_face = pos[(pos[:, 2] >= bmin[2] + 0.35 * dz) & (pos[:, 2] <= bmin[2] + 0.65 * dz) & (np.abs(pos[:, 1]) <= 0.20 * dy)]
        nose_pt = mid_face[int(np.argmax(mid_face[:, 0]))] if len(mid_face) else pos[int(np.argmax(pos[:, 0]))]
        _add("nose_tip", nose_pt, 0.90)

        forehead_band = pos[(pos[:, 2] >= bmin[2] + 0.68 * dz) & (pos[:, 2] <= bmin[2] + 0.85 * dz) & (np.abs(pos[:, 1]) <= 0.20 * dy)]
        if len(forehead_band):
            _add("forehead", forehead_band[int(np.argmax(forehead_band[:, 0]))], 0.85)

        # Back of skull (upper & lower occiput) and temples for 3D cranial envelope
        back_band = pos[(pos[:, 2] >= bmin[2] + 0.45 * dz) & (pos[:, 2] <= bmin[2] + 0.70 * dz) & (np.abs(pos[:, 1]) <= 0.20 * dy)]
        if len(back_band):
            _add("back_of_head", back_band[int(np.argmin(back_band[:, 0]))], 0.85)
        occ_up = pos[(pos[:, 2] >= bmin[2] + 0.70 * dz) & (pos[:, 2] <= bmin[2] + 0.88 * dz) & (np.abs(pos[:, 1]) <= 0.22 * dy)]
        if len(occ_up):
            _add("occiput_upper", occ_up[int(np.argmin(occ_up[:, 0]))], 0.85)
        occ_lo = pos[(pos[:, 2] >= bmin[2] + 0.20 * dz) & (pos[:, 2] <= bmin[2] + 0.44 * dz) & (np.abs(pos[:, 1]) <= 0.22 * dy)]
        if len(occ_lo):
            _add("occiput_lower", occ_lo[int(np.argmin(occ_lo[:, 0]))], 0.85)

        for side, sign in (("left_temple", 1.0), ("right_temple", -1.0)):
            tmp_band = pos[(pos[:, 2] >= bmin[2] + 0.62 * dz) & (pos[:, 2] <= bmin[2] + 0.78 * dz) & (pos[:, 1] * sign > 0.03)]
            if len(tmp_band):
                idx_t = int(np.argmax(tmp_band[:, 1]) if sign > 0 else np.argmin(tmp_band[:, 1]))
                _add(side, tmp_band[idx_t], 0.80)

        if len(neck_band) >= 4:
            _add("neck_front", neck_band[int(np.argmax(neck_band[:, 0]))], 0.85)
            _add("neck_back", neck_band[int(np.argmin(neck_band[:, 0]))], 0.85)
            _add("neck_left", neck_band[int(np.argmax(neck_band[:, 1]))], 0.85)
            _add("neck_right", neck_band[int(np.argmin(neck_band[:, 1]))], 0.85)

        # Eye centers (deepest socket in front upper-mid face)
        for side, sign in (("left_eye_center", 1.0), ("right_eye_center", -1.0)):
            eye_band = pos[
                (pos[:, 2] >= bmin[2] + 0.52 * dz)
                & (pos[:, 2] <= bmin[2] + 0.65 * dz)
                & (pos[:, 1] * sign >= 0.015)
                & (pos[:, 1] * sign <= 0.055)
                & (pos[:, 0] > cx)
            ]
            if len(eye_band):
                _add(side, eye_band[int(np.argmin(eye_band[:, 0]))], 0.80)
            else:
                lset.unreliable_landmarks.append(side)

        # Nose bridge (saddle between eyes, restricted to midline)
        bridge_band = pos[(pos[:, 2] >= bmin[2] + 0.54 * dz) & (pos[:, 2] <= bmin[2] + 0.64 * dz) & (np.abs(pos[:, 1]) <= 0.005) & (pos[:, 0] > cx)]
        if len(bridge_band):
            _add("nose_bridge", bridge_band[int(np.argmin(bridge_band[:, 0]))], 0.80)
        else:
            lset.unreliable_landmarks.append("nose_bridge")

        # Nostrils (lateral wings below nose tip)
        for side, sign in (("left_nostril", 1.0), ("right_nostril", -1.0)):
            nos_band = pos[
                (np.abs(pos[:, 2] - (nose_pt[2] - 0.008)) <= 0.010)
                & (pos[:, 1] * sign >= 0.010)
                & (pos[:, 1] * sign <= 0.025)
                & (pos[:, 0] > cx)
            ]
            if len(nos_band):
                _add(side, nos_band.mean(axis=0), 0.75)
            else:
                lset.unreliable_landmarks.append(side)

        # Mouth center & corners
        mouth_band = pos[(pos[:, 2] >= bmin[2] + 0.22 * dz) & (pos[:, 2] <= bmin[2] + 0.36 * dz) & (np.abs(pos[:, 1]) <= 0.012) & (pos[:, 0] > cx)]
        if len(mouth_band):
            m_pt = mouth_band[int(np.argmax(mouth_band[:, 0]))]
            _add("mouth_center", m_pt, 0.80)
            for side, sign in (("left_mouth_corner", 1.0), ("right_mouth_corner", -1.0)):
                mc_band = pos[
                    (np.abs(pos[:, 2] - m_pt[2]) <= 0.012)
                    & (pos[:, 1] * sign >= 0.018)
                    & (pos[:, 1] * sign <= 0.032)
                    & (pos[:, 0] > cx)
                ]
                if len(mc_band):
                    _add(side, mc_band.mean(axis=0), 0.75)
                else:
                    lset.unreliable_landmarks.append(side)
        else:
            lset.unreliable_landmarks.extend(["mouth_center", "left_mouth_corner", "right_mouth_corner"])

        return lset

    if region == "upper":
        neck_band = pos[pos[:, 2] >= bmax[2] - 0.08 * dz]
        _add("neck", neck_band.mean(axis=0) if len(neck_band) else pos[int(np.argmax(pos[:, 2]))], 0.90)
        waist_band = pos[pos[:, 2] <= bmin[2] + 0.08 * dz]
        _add("waist_center", waist_band.mean(axis=0) if len(waist_band) else pos[int(np.argmin(pos[:, 2]))], 0.90)
        chest_band = pos[(pos[:, 2] >= bmin[2] + 0.55 * dz) & (pos[:, 2] <= bmin[2] + 0.72 * dz) & (np.abs(pos[:, 1]) <= 0.03)]
        if not len(chest_band):
            chest_band = pos[(pos[:, 2] >= bmin[2] + 0.55 * dz) & (pos[:, 2] <= bmin[2] + 0.72 * dz) & (np.abs(pos[:, 1]) <= 0.15 * dy)]
        if len(chest_band):
            _add("chest_center", chest_band[int(np.argmax(chest_band[:, 0]))], 0.85)
            _add("back_center", chest_band[int(np.argmin(chest_band[:, 0]))], 0.85)

        l_wrist = pos[int(np.argmax(pos[:, 1]))]
        r_wrist = pos[int(np.argmin(pos[:, 1]))]
        _add("left_wrist", l_wrist, 0.90)
        _add("right_wrist", r_wrist, 0.90)

        sh_z = bmin[2] + 0.80 * dz
        sh_band = pos[(np.abs(pos[:, 2] - sh_z) <= 0.08 * dz) & (np.abs(pos[:, 1]) <= 0.22 * dy)]
        if len(sh_band) >= 4:
            l_sh = np.array([sh_band[:, 0].mean(), sh_band[:, 1].max() * 0.85, sh_z], dtype=np.float32)
            r_sh = np.array([sh_band[:, 0].mean(), sh_band[:, 1].min() * 0.85, sh_z], dtype=np.float32)
            _add("left_shoulder", l_sh, 0.80)
            _add("right_shoulder", r_sh, 0.80)
            _add("left_elbow", 0.5 * (l_sh + l_wrist), 0.70)
            _add("right_elbow", 0.5 * (r_sh + r_wrist), 0.70)
            _add("left_armpit", np.array([l_sh[0], l_sh[1] * 0.85, sh_z - 0.12 * dz], dtype=np.float32), 0.70)
            _add("right_armpit", np.array([r_sh[0], r_sh[1] * 0.85, sh_z - 0.12 * dz], dtype=np.float32), 0.70)
        else:
            lset.unreliable_landmarks.extend(["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_armpit", "right_armpit"])
        return lset

    if region == "lower":
        waist_band = pos[pos[:, 2] >= bmax[2] - 0.06 * dz]
        _add("waist", waist_band.mean(axis=0) if len(waist_band) else pos[int(np.argmax(pos[:, 2]))], 0.90)
        if len(waist_band) >= 4:
            waist_mid = waist_band[np.abs(waist_band[:, 1]) <= 0.03]
            if not len(waist_mid):
                waist_mid = waist_band
            _add("waist_front", waist_mid[int(np.argmax(waist_mid[:, 0]))], 0.85)
            _add("waist_back", waist_mid[int(np.argmin(waist_mid[:, 0]))], 0.85)
            _add("waist_left", waist_band[int(np.argmax(waist_band[:, 1]))], 0.85)
            _add("waist_right", waist_band[int(np.argmin(waist_band[:, 1]))], 0.85)

        hip_band = pos[(pos[:, 2] >= bmin[2] + 0.72 * dz) & (pos[:, 2] <= bmin[2] + 0.88 * dz)]
        if len(hip_band) >= 4:
            _add("left_hip", hip_band[int(np.argmax(hip_band[:, 1]))], 0.85)
            _add("right_hip", hip_band[int(np.argmin(hip_band[:, 1]))], 0.85)
            l_but = hip_band[hip_band[:, 1] > 0.02]
            r_but = hip_band[hip_band[:, 1] < -0.02]
            if len(l_but):
                _add("buttock_left", l_but[int(np.argmin(l_but[:, 0]))], 0.80)
            if len(r_but):
                _add("buttock_right", r_but[int(np.argmin(r_but[:, 0]))], 0.80)

        groin_band = pos[(pos[:, 2] >= bmin[2] + 0.55 * dz) & (pos[:, 2] <= bmin[2] + 0.82 * dz) & (np.abs(pos[:, 1]) <= 0.03)]
        if len(groin_band):
            _add("groin_center", groin_band[int(np.argmin(groin_band[:, 2]))], 0.80)

        for side, sign in (("left", 1.0), ("right", -1.0)):
            knee_band = pos[(np.abs(pos[:, 2] - (bmin[2] + 0.45 * dz)) <= 0.05 * dz) & (pos[:, 1] * sign > 0.01)]
            if len(knee_band):
                _add(f"{side}_knee", knee_band.mean(axis=0), 0.75)
            else:
                lset.unreliable_landmarks.append(f"{side}_knee")
            ank_band = pos[(np.abs(pos[:, 2] - (bmin[2] + 0.10 * dz)) <= 0.04 * dz) & (pos[:, 1] * sign > 0.01)]
            if len(ank_band):
                _add(f"{side}_ankle", ank_band.mean(axis=0), 0.75)
            else:
                lset.unreliable_landmarks.append(f"{side}_ankle")

            foot_pts = pos[(pos[:, 2] <= bmin[2] + 0.06 * dz) & (pos[:, 1] * sign > 0.01)]
            if len(foot_pts) >= 2:
                _add(f"{side}_foot", foot_pts.mean(axis=0), 0.85)
                _add(f"{side}_toe", foot_pts[int(np.argmax(foot_pts[:, 0]))], 0.85)
                _add(f"{side}_heel", foot_pts[int(np.argmin(foot_pts[:, 0]))], 0.85)
        return lset

    raise ValidationError(f"Unsupported landmark region: '{region}'")


def merge_manual_landmarks(base: LandmarkSet, manual_points: Dict[str, NDArray[np.float32]]) -> LandmarkSet:
    """Overlay manually annotated landmarks (confidence=1.0) onto a LandmarkSet."""
    merged = LandmarkSet(
        region=base.region,
        coordinate_system=base.coordinate_system,
        source=f"{base.source}+manual",
        points=dict(base.points),
        unreliable_landmarks=[k for k in base.unreliable_landmarks if k not in manual_points],
    )
    for name, pt in manual_points.items():
        merged.points[name] = LandmarkPoint(
            name=name,
            position=np.asarray(pt, dtype=np.float32),
            region=base.region,
            source="manual",
            confidence=1.0,
            coordinate_system=base.coordinate_system,
        )
    return merged
