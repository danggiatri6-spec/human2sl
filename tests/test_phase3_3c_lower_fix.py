"""Phase 3.3C Tests: Lower Body Pelvis/Waist & Foot Correspondence Fix and End-to-End."""

from pathlib import Path

import numpy as np
import pytest

from human2sl.core.coordinate_engine import (
    CoordinateSystem,
    apply_transform_to_mesh,
    normalize_avatar_orientation,
)
from human2sl.core.head_uv_diagnostics import (
    classify_invalid_faces,
    compute_uv_islands,
    rasterize_theoretical_uv_mask,
)
from human2sl.core.landmarks import extract_geometric_landmarks
from human2sl.core.pose_normalization import normalize_pose_to_sl
from human2sl.core.split_engine import split_body_upper_lower, split_head_and_body
from human2sl.core.surface_correspondence import SurfaceCorrespondenceEngine
from human2sl.core.texture_engine import load_texture
from human2sl.core.texture_remap import remap_texture
from human2sl.core.texture_seam import fuse_neck_seam
from human2sl.core.uv_mapping import UVMappingData, UVMappingEngine
from human2sl.io.llm_loader import load_llm
from human2sl.io.makehuman_importer import import_makehuman_obj

SL_UPPER_LLM = Path("assets/reference/sl_avatar/upper/avatar_upper_body.llm")
SL_LOWER_LLM = Path("assets/reference/sl_avatar/lower/avatar_lower_body.llm")
MH_DATA = Path(r"C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data")
REAL_BASE_OBJ = MH_DATA / "3dobjs" / "base.obj"
FEMALE_TARGET = MH_DATA / "targets" / "macrodetails" / "african-female-young.target"
REAL_SKIN_JPG = Path(r"C:\Users\Administrator\3d-gen\public\assets\textures\skin_young_african_female.jpg")


@pytest.mark.skipif(
    not (
        SL_UPPER_LLM.is_file()
        and SL_LOWER_LLM.is_file()
        and REAL_BASE_OBJ.is_file()
        and FEMALE_TARGET.is_file()
        and REAL_SKIN_JPG.is_file()
    ),
    reason="Real MakeHuman or SL assets not present",
)
def test_lower_pelvis_foot_fix_no_lr_crossing_and_1024_2048() -> None:
    real_skin = load_texture(REAL_SKIN_JPG)
    b = import_makehuman_obj(REAL_BASE_OBJ, target_paths=[FEMALE_TARGET], body_group_only=True)
    _, tf = normalize_avatar_orientation(b.mesh, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP)
    mh_body = apply_transform_to_mesh(split_head_and_body(b.mesh).body_mesh, tf)
    mh_upper, _ = split_body_upper_lower(mh_body, waist_ratio=0.62)
    _, mh_lower = split_body_upper_lower(mh_body, waist_ratio=0.70)

    sl_upper = load_llm(SL_UPPER_LLM)
    sl_lower = load_llm(SL_LOWER_LLM)

    lm_l = extract_geometric_landmarks(mh_lower, "lower", CoordinateSystem.SL_Z_UP)
    for required in ("left_hip", "right_hip", "groin_center", "left_heel", "left_toe", "right_heel", "right_toe"):
        assert required in lm_l.points

    pose_l = normalize_pose_to_sl(mh_lower, sl_lower, "lower")
    assert pose_l.landmark_error_after_m < 0.04

    corr_l = SurfaceCorrespondenceEngine(
        max_distance_m=0.06, max_normal_angle_deg=65.0, max_roundtrip_m=0.06
    ).compute_correspondence(pose_l.normalized_mesh, sl_lower, "lower", enforce_lr_symmetry=True)

    # Valid ratio jumped from 81.98% to >92%, mean <= 22mm, p95 <= 45mm
    assert corr_l.report.valid_coverage_ratio > 0.92
    assert corr_l.report.mean_error_m <= 0.022
    assert corr_l.report.p95_error_m <= 0.045
    assert corr_l.report.invalid_count > 0  # Genuine remaining invalid faces kept invalid

    # Zero left/right leg or foot crossing
    lr_cross = sum(
        1
        for p in corr_l.projections
        if p.is_valid and abs(p.target_point[1]) > 0.03 and p.target_point[1] * p.projected_point[1] < -0.001
    )
    assert lr_cross == 0

    _, inv_counts = classify_invalid_faces(sl_lower, corr_l)
    assert sum(inv_counts.values()) == corr_l.report.invalid_count

    _, f2i = compute_uv_islands(sl_lower)
    _, isl_1024 = rasterize_theoretical_uv_mask(sl_lower, 1024, supersample=2, face_to_island=f2i)
    _, isl_2048 = rasterize_theoretical_uv_mask(sl_lower, 2048, supersample=1, face_to_island=f2i)

    valid_pairs = [(p.source_face_idx, p.target_face_idx) for p in corr_l.projections if p.is_valid]
    reg_l = UVMappingEngine().build_region_mapping(
        mh_lower, sl_lower.uvs, sl_lower.face_uv_indices, valid_pairs, "lower", skip_degenerate=True
    )
    mapping_l = UVMappingData("mh_lower", "sl_lower", {"lower": reg_l})

    r1024 = remap_texture(
        real_skin, mapping_l, "lower", target_size=1024, supersample=2, padding_iterations=6,
        island_mask=isl_1024, keep_native_blank_transparent=True, enable_trace=True,
    )
    r2048 = remap_texture(
        real_skin, mapping_l, "lower", target_size=2048, supersample=1, padding_iterations=8,
        island_mask=isl_2048, keep_native_blank_transparent=True, enable_trace=True,
    )
    assert r1024.pixel_trace_summary is not None and r2048.pixel_trace_summary is not None
    assert r1024.pixel_trace_summary["sampled_successfully"] / (1024 * 1024) > 0.59
    assert abs(r1024.report.coverage_ratio - r2048.report.coverage_ratio) < 0.02

    # Waist seam regression with Upper
    _, u_f2i = compute_uv_islands(sl_upper)
    _, u_isl = rasterize_theoretical_uv_mask(sl_upper, 1024, supersample=2, face_to_island=u_f2i)
    pose_u = normalize_pose_to_sl(mh_upper, sl_upper, "upper")
    corr_u = SurfaceCorrespondenceEngine(
        max_distance_m=0.06, max_normal_angle_deg=65.0, max_roundtrip_m=0.06
    ).compute_correspondence(pose_u.normalized_mesh, sl_upper, "upper", enforce_lr_symmetry=True)
    u_pairs = [(p.source_face_idx, p.target_face_idx) for p in corr_u.projections if p.is_valid]
    u_reg = UVMappingEngine().build_region_mapping(
        mh_upper, sl_upper.uvs, sl_upper.face_uv_indices, u_pairs, "upper", skip_degenerate=True
    )
    u_tex = remap_texture(
        real_skin, UVMappingData("mh_u", "sl_u", {"upper": u_reg}), "upper",
        target_size=1024, supersample=2, padding_iterations=6, island_mask=u_isl, keep_native_blank_transparent=True,
    ).remapped_texture

    u_wv = np.where(sl_upper.positions[:, 2] <= sl_upper.positions[:, 2].min() + 0.015)[0]
    l_wv = np.where(sl_lower.positions[:, 2] >= sl_lower.positions[:, 2].max() - 0.015)[0]
    nw = min(len(u_wv), len(l_wv), 32)
    wf = fuse_neck_seam(
        u_tex,
        r1024.remapped_texture,
        np.clip(sl_upper.uvs[u_wv[:nw]], 0.01, 0.99).astype(np.float32),
        np.clip(sl_lower.uvs[l_wv[:nw]], 0.01, 0.99).astype(np.float32),
        fusion_strength=0.6,
        feather_width_px=8,
    )
    assert wf.report.after_mean_diff < wf.report.before_mean_diff
