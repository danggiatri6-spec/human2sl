"""Pose Normalization: align MakeHuman A-pose/proportions to SL T-pose using landmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.landmarks import LandmarkSet, extract_geometric_landmarks
from human2sl.core.mesh_engine import compute_vertex_normals
from human2sl.core.models import MeshData
from human2sl.logging_config import ValidationError


@dataclass
class PoseNormalizationResult:
    """Result of normalizing a MakeHuman region mesh toward an SL target mesh."""

    normalized_mesh: MeshData
    source_mesh: MeshData
    region: str
    landmark_names: List[str]
    landmark_error_before_m: float
    landmark_error_after_m: float
    arm_rotation_deg: Tuple[float, float] = (0.0, 0.0)
    unreliable_joints: List[str] = field(default_factory=list)


def _fit_tps_3d(
    src_pts: NDArray[np.float32],
    dst_pts: NDArray[np.float32],
    reg: float = 1e-3,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Fit a regularized 3D Thin-Plate Spline (phi(r) = r) from src_pts to dst_pts."""
    n = src_pts.shape[0]
    s = src_pts.astype(np.float64)
    d = dst_pts.astype(np.float64)

    diff = s[:, None, :] - s[None, :, :]
    k = np.linalg.norm(diff, axis=2) + reg * np.eye(n)
    p = np.hstack([np.ones((n, 1)), s])  # (N, 4)

    top = np.hstack([k, p])
    bot = np.hstack([p.T, np.zeros((4, 4))])
    a_mat = np.vstack([top, bot])
    rhs = np.vstack([d, np.zeros((4, 3))])

    coeffs, _, _, _ = np.linalg.lstsq(a_mat, rhs, rcond=None)
    w = coeffs[:n]
    v = coeffs[n:]  # (4, 3): translation + affine
    return s, w, v


def _eval_tps_3d(
    pts: NDArray[np.float32],
    ctrl: NDArray[np.float64],
    w: NDArray[np.float64],
    v: NDArray[np.float64],
) -> NDArray[np.float32]:
    p64 = pts.astype(np.float64)
    # Evaluate in chunks to keep memory small
    out = np.empty_like(p64)
    chunk = 2048
    for i in range(0, p64.shape[0], chunk):
        sub = p64[i : i + chunk]
        r = np.linalg.norm(sub[:, None, :] - ctrl[None, :, :], axis=2)
        p_lin = np.hstack([np.ones((sub.shape[0], 1)), sub])
        out[i : i + chunk] = r @ w + p_lin @ v
    return out.astype(np.float32)


def _rotate_around_x(pts: NDArray[np.float32], pivot: NDArray[np.float32], angle_rad: float) -> NDArray[np.float32]:
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    rel = pts - pivot
    y_new = c * rel[:, 1] - s * rel[:, 2]
    z_new = s * rel[:, 1] + c * rel[:, 2]
    out = rel.copy()
    out[:, 1] = y_new
    out[:, 2] = z_new
    return (out + pivot).astype(np.float32)


def _signed_yz_angle(vec_a: NDArray[np.float32], vec_b: NDArray[np.float32]) -> float:
    a = np.array([vec_a[1], vec_a[2]], dtype=np.float64)
    b = np.array([vec_b[1], vec_b[2]], dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    a /= na
    b /= nb
    cross = a[0] * b[1] - a[1] * b[0]
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(np.arctan2(cross, dot))


def _laplacian_shrinkwrap(
    mh_pos: NDArray[np.float32],
    mh_faces: NDArray[np.int32],
    sl_mesh: MeshData,
    iterations: int = 3,
    pull_weight: float = 0.45,
    smooth_weight: float = 0.30,
    max_dist: float = 0.06,
    min_cos: float = 0.20,
    enforce_lr_side: bool = True,
    exclude_small_sl_islands: bool = False,
) -> NDArray[np.float32]:
    """Laplacian-regularized non-rigid surface shrinkwrap from mh_pos onto sl_mesh."""
    from human2sl.core.head_uv_diagnostics import compute_uv_islands
    from human2sl.core.texture_remap import _closest_points_batch, _outward_normals

    sl_f = sl_mesh.face_vertex_indices
    if exclude_small_sl_islands and sl_mesh.has_uvs and sl_mesh.face_uv_indices is not None:
        islands, f2i = compute_uv_islands(sl_mesh)
        keep_ids = [idx for idx, isl in enumerate(islands) if len(isl) >= 100]
        if keep_ids:
            keep_mask = np.isin(f2i, keep_ids)
            if np.any(keep_mask):
                sl_f = sl_f[keep_mask]

    sa = sl_mesh.positions[sl_f[:, 0]]
    sb = sl_mesh.positions[sl_f[:, 1]]
    sc = sl_mesh.positions[sl_f[:, 2]]
    s_cent = (sa + sb + sc) / 3.0
    sn, _ = _outward_normals(sl_mesh.positions, sl_f)

    # Precompute undirected edges for fast umbrella Laplacian
    e01 = mh_faces[:, [0, 1]]
    e12 = mh_faces[:, [1, 2]]
    e20 = mh_faces[:, [2, 0]]
    edges = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
    u_idx, v_idx = edges[:, 0], edges[:, 1]
    deg = np.zeros(mh_pos.shape[0], dtype=np.float32)
    np.add.at(deg, u_idx, 1.0)
    deg = np.maximum(deg, 1.0)

    pos = mh_pos.astype(np.float32, copy=True)
    k = min(12, sa.shape[0])
    max_d2 = max_dist * max_dist
    n_v = pos.shape[0]

    for _ in range(iterations):
        _, vn = _outward_normals(pos, mh_faces)
        target = pos.copy()
        ok_all = np.zeros(n_v, dtype=bool)
        for s in range(0, n_v, 512):
            e = min(n_v, s + 512)
            c = e - s
            d2c = np.sum((pos[s:e, None, :] - s_cent[None, :, :]) ** 2, axis=2)
            cand = np.argpartition(d2c, k - 1, axis=1)[:, :k]
            flat = cand.reshape(-1)
            pts = np.repeat(pos[s:e], k, axis=0)
            bary, d2 = _closest_points_batch(pts, sa[flat], sb[flat], sc[flat])
            dots = np.sum(np.repeat(vn[s:e], k, axis=0) * sn[flat], axis=1)
            valid = (dots >= min_cos) & (d2 <= max_d2)
            if enforce_lr_side:
                py = pts[:, 1]
                sy = s_cent[flat, 1]
                valid &= (np.abs(py) <= 0.015) | (py * sy >= -0.005)
            d2m = np.where(valid, d2, np.inf).reshape(c, k)
            bi = np.argmin(d2m, axis=1)
            bd = d2m[np.arange(c), bi]
            ok = np.isfinite(bd)
            if np.any(ok):
                win_b = bary.reshape(c, k, 3)[np.arange(c)[ok], bi[ok]]
                win_t = cand[np.arange(c)[ok], bi[ok]]
                q = (
                    win_b[:, 0:1] * sa[win_t]
                    + win_b[:, 1:2] * sb[win_t]
                    + win_b[:, 2:3] * sc[win_t]
                )
                target[s:e][ok] = q
                ok_all[s:e] = ok

        pos[ok_all] = (1.0 - pull_weight) * pos[ok_all] + pull_weight * target[ok_all]
        # Umbrella Laplacian smoothing pass
        nbr_sum = np.zeros_like(pos)
        np.add.at(nbr_sum, u_idx, pos[v_idx])
        nbr_avg = nbr_sum / deg[:, None]
        pos = (1.0 - smooth_weight) * pos + smooth_weight * nbr_avg

    return pos.astype(np.float32)


def normalize_pose_to_sl(
    mh_mesh: MeshData,
    sl_mesh: MeshData,
    region: str,
    mh_landmarks: Optional[LandmarkSet] = None,
    sl_landmarks: Optional[LandmarkSet] = None,
) -> PoseNormalizationResult:
    """Normalize MakeHuman mesh pose/proportions toward SL target mesh (non-destructive)."""
    if region not in ("head", "upper", "lower"):
        raise ValidationError(f"Unsupported pose normalization region: '{region}'")

    lm_mh = mh_landmarks or extract_geometric_landmarks(mh_mesh, region, CoordinateSystem.SL_Z_UP)
    lm_sl = sl_landmarks or extract_geometric_landmarks(sl_mesh, region, CoordinateSystem.SL_Z_UP)

    matched_names, src_pts, dst_pts = lm_mh.get_paired_arrays(lm_sl, min_confidence=0.5)
    if len(matched_names) < 4:
        raise ValidationError(
            f"Need at least 4 paired landmarks for '{region}', got {len(matched_names)}"
        )

    err_before = float(np.linalg.norm(src_pts - dst_pts, axis=1).mean())
    new_pos = mh_mesh.positions.copy()
    arm_deg = (0.0, 0.0)

    if region == "head":
        ctrl, w, v = _fit_tps_3d(src_pts, dst_pts, reg=5e-4)
        new_pos = _eval_tps_3d(new_pos, ctrl, w, v)
        new_pos = _laplacian_shrinkwrap(
            new_pos, mh_mesh.face_vertex_indices, sl_mesh,
            iterations=3, pull_weight=0.45, smooth_weight=0.30,
            max_dist=0.04, min_cos=0.20, enforce_lr_side=True,
            exclude_small_sl_islands=True,
        )
    elif region == "upper":
        # 1. Align torso center/scale first using neck, waist_center, chest_center
        mh_sh_l = lm_mh.points["left_shoulder"].position
        mh_sh_r = lm_mh.points["right_shoulder"].position
        sl_sh_l = lm_sl.points["left_shoulder"].position
        sl_sh_r = lm_sl.points["right_shoulder"].position

        # Rotate arms from MakeHuman A-pose to SL T-pose around shoulder pivots
        ang_l = _signed_yz_angle(
            lm_mh.points["left_wrist"].position - mh_sh_l,
            lm_sl.points["left_wrist"].position - sl_sh_l,
        )
        ang_r = _signed_yz_angle(
            lm_mh.points["right_wrist"].position - mh_sh_r,
            lm_sl.points["right_wrist"].position - sl_sh_r,
        )
        arm_deg = (float(np.degrees(ang_l)), float(np.degrees(ang_r)))

        # Smooth blend weight starting at shoulder Y outward
        l_mask = new_pos[:, 1] > mh_sh_l[1] * 0.85
        if np.any(l_mask):
            span_l = max(float(new_pos[l_mask, 1].max() - mh_sh_l[1] * 0.85), 1e-4)
            w_l = np.clip((new_pos[l_mask, 1] - mh_sh_l[1] * 0.85) / (0.25 * span_l), 0.0, 1.0)
            rot_l = _rotate_around_x(new_pos[l_mask], mh_sh_l, ang_l)
            new_pos[l_mask] = (1.0 - w_l[:, None]) * new_pos[l_mask] + w_l[:, None] * rot_l

        r_mask = new_pos[:, 1] < mh_sh_r[1] * 0.85
        if np.any(r_mask):
            span_r = max(float(mh_sh_r[1] * 0.85 - new_pos[r_mask, 1].min()), 1e-4)
            w_r = np.clip((mh_sh_r[1] * 0.85 - new_pos[r_mask, 1]) / (0.25 * span_r), 0.0, 1.0)
            rot_r = _rotate_around_x(new_pos[r_mask], mh_sh_r, ang_r)
            new_pos[r_mask] = (1.0 - w_r[:, None]) * new_pos[r_mask] + w_r[:, None] * rot_r

        # Re-extract landmarks after arm elevation and fit regularized TPS
        temp_mesh = MeshData(
            name=mh_mesh.name,
            positions=new_pos,
            face_vertex_indices=mh_mesh.face_vertex_indices,
        )
        lm_after_arm = extract_geometric_landmarks(temp_mesh, "upper", CoordinateSystem.SL_Z_UP)
        _, src2, dst2 = lm_after_arm.get_paired_arrays(lm_sl, min_confidence=0.5)
        ctrl, w, v = _fit_tps_3d(src2, dst2, reg=3e-3)
        new_pos = _eval_tps_3d(new_pos, ctrl, w, v)
        new_pos = _laplacian_shrinkwrap(
            new_pos, mh_mesh.face_vertex_indices, sl_mesh,
            iterations=3, pull_weight=0.45, smooth_weight=0.30,
            max_dist=0.06, min_cos=0.25, enforce_lr_side=True,
        )
    elif region == "lower":
        ctrl, w, v = _fit_tps_3d(src_pts, dst_pts, reg=3e-3)
        new_pos = _eval_tps_3d(new_pos, ctrl, w, v)
        new_pos = _laplacian_shrinkwrap(
            new_pos, mh_mesh.face_vertex_indices, sl_mesh,
            iterations=3, pull_weight=0.45, smooth_weight=0.30,
            max_dist=0.07, min_cos=0.25, enforce_lr_side=True,
        )

    norm_mesh = MeshData(
        name=f"{mh_mesh.name}_pose_norm",
        positions=new_pos,
        uvs=mh_mesh.uvs.copy(),
        normals=mh_mesh.normals.copy(),
        face_vertex_indices=mh_mesh.face_vertex_indices.copy(),
        face_uv_indices=mh_mesh.face_uv_indices.copy() if mh_mesh.face_uv_indices is not None else None,
        face_normal_indices=mh_mesh.face_normal_indices.copy() if mh_mesh.face_normal_indices is not None else None,
        source_vertex_indices=mh_mesh.source_vertex_indices.copy() if mh_mesh.source_vertex_indices is not None else None,
        source_uv_indices=mh_mesh.source_uv_indices.copy() if mh_mesh.source_uv_indices is not None else None,
    )
    norm_mesh = compute_vertex_normals(norm_mesh)

    lm_final = extract_geometric_landmarks(norm_mesh, region, CoordinateSystem.SL_Z_UP)
    _, src_f, dst_f = lm_final.get_paired_arrays(lm_sl, min_confidence=0.5)
    err_after = float(np.linalg.norm(src_f - dst_f, axis=1).mean()) if len(src_f) else err_before

    return PoseNormalizationResult(
        normalized_mesh=norm_mesh,
        source_mesh=mh_mesh,
        region=region,
        landmark_names=matched_names,
        landmark_error_before_m=err_before,
        landmark_error_after_m=err_after,
        arm_rotation_deg=arm_deg,
        unreliable_joints=list(lm_mh.unreliable_landmarks),
    )


def normalize_full_body_to_sl(
    mh_body: MeshData,
    sl_upper: MeshData,
    sl_lower: MeshData,
) -> MeshData:
    """Align a combined MakeHuman body mesh (A-pose, SL_Z_UP) to SL T-pose & proportions."""
    from human2sl.core.split_engine import split_body_upper_lower

    mh_upper, mh_lower = split_body_upper_lower(mh_body, waist_ratio=0.62)
    lm_mh_u = extract_geometric_landmarks(mh_upper, "upper", CoordinateSystem.SL_Z_UP)
    lm_sl_u = extract_geometric_landmarks(sl_upper, "upper", CoordinateSystem.SL_Z_UP)

    new_pos = mh_body.positions.copy()
    mh_sh_l = lm_mh_u.points["left_shoulder"].position
    mh_sh_r = lm_mh_u.points["right_shoulder"].position
    sl_sh_l = lm_sl_u.points["left_shoulder"].position
    sl_sh_r = lm_sl_u.points["right_shoulder"].position

    ang_l = _signed_yz_angle(
        lm_mh_u.points["left_wrist"].position - mh_sh_l,
        lm_sl_u.points["left_wrist"].position - sl_sh_l,
    )
    ang_r = _signed_yz_angle(
        lm_mh_u.points["right_wrist"].position - mh_sh_r,
        lm_sl_u.points["right_wrist"].position - sl_sh_r,
    )

    # Rotate only upper-body arm vertices (above waist) around shoulder pivots
    waist_z = float(lm_mh_u.points["waist_center"].position[2])
    l_mask = (new_pos[:, 1] > mh_sh_l[1] * 0.85) & (new_pos[:, 2] >= waist_z)
    if np.any(l_mask):
        span_l = max(float(new_pos[l_mask, 1].max() - mh_sh_l[1] * 0.85), 1e-4)
        w_l = np.clip((new_pos[l_mask, 1] - mh_sh_l[1] * 0.85) / (0.25 * span_l), 0.0, 1.0)
        rot_l = _rotate_around_x(new_pos[l_mask], mh_sh_l, ang_l)
        new_pos[l_mask] = (1.0 - w_l[:, None]) * new_pos[l_mask] + w_l[:, None] * rot_l

    r_mask = (new_pos[:, 1] < mh_sh_r[1] * 0.85) & (new_pos[:, 2] >= waist_z)
    if np.any(r_mask):
        span_r = max(float(mh_sh_r[1] * 0.85 - new_pos[r_mask, 1].min()), 1e-4)
        w_r = np.clip((mh_sh_r[1] * 0.85 - new_pos[r_mask, 1]) / (0.25 * span_r), 0.0, 1.0)
        rot_r = _rotate_around_x(new_pos[r_mask], mh_sh_r, ang_r)
        new_pos[r_mask] = (1.0 - w_r[:, None]) * new_pos[r_mask] + w_r[:, None] * rot_r

    arm_lifted = MeshData(
        name=mh_body.name,
        positions=new_pos,
        face_vertex_indices=mh_body.face_vertex_indices,
    )
    arm_u, arm_l = split_body_upper_lower(arm_lifted, waist_ratio=0.62)
    lm_u2 = extract_geometric_landmarks(arm_u, "upper", CoordinateSystem.SL_Z_UP)
    lm_l2 = extract_geometric_landmarks(arm_l, "lower", CoordinateSystem.SL_Z_UP)
    lm_sl_l = extract_geometric_landmarks(sl_lower, "lower", CoordinateSystem.SL_Z_UP)

    _, src_u, dst_u = lm_u2.get_paired_arrays(lm_sl_u, min_confidence=0.5)
    _, src_l, dst_l = lm_l2.get_paired_arrays(lm_sl_l, min_confidence=0.5)
    src_all = np.vstack([src_u, src_l])
    dst_all = np.vstack([dst_u, dst_l])

    ctrl, w, v = _fit_tps_3d(src_all, dst_all, reg=5e-3)
    final_pos = _eval_tps_3d(new_pos, ctrl, w, v)

    norm_body = MeshData(
        name=f"{mh_body.name}_sl_tpose",
        positions=final_pos,
        uvs=mh_body.uvs.copy(),
        normals=mh_body.normals.copy(),
        face_vertex_indices=mh_body.face_vertex_indices.copy(),
        face_uv_indices=mh_body.face_uv_indices.copy() if mh_body.face_uv_indices is not None else None,
        face_normal_indices=mh_body.face_normal_indices.copy() if mh_body.face_normal_indices is not None else None,
        source_vertex_indices=mh_body.source_vertex_indices.copy() if mh_body.source_vertex_indices is not None else None,
        source_uv_indices=mh_body.source_uv_indices.copy() if mh_body.source_uv_indices is not None else None,
    )
    return compute_vertex_normals(norm_body)
