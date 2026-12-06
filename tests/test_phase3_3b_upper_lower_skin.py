"""Phase 3.3B Tests: Real MakeHuman -> SL Upper & Lower Body Skin Conversion and Seams."""

from pathlib import Path

import numpy as np
import pytest

from human2sl.core.coordinate_engine import (
    CoordinateSystem,
    apply_transform_to_mesh,
    normalize_avatar_orientation,
)
from human2sl.core.head_uv_diagnostics import (
    build_face_trace_records,
    compute_uv_islands,
    rasterize_theoretical_uv_mask,
)
from human2sl.core.pose_normalization import normalize_pose_to_sl
from human2sl.core.split_engine import split_body_upper_lower, split_head_and_body
from human2sl.core.surface_correspondence import SurfaceCorrespondenceEngine
from human2sl.core.texture_engine import load_texture
from human2sl.core.texture_remap import remap_texture
from human2sl.core.texture_seam import ProtectedUVRegion, fuse_neck_seam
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
    reason="Real MakeHuman or SL Upper/Lower assets not present",
)
def test_real_upper_and_lower_skin_conversion_and_waist_seam() -> None:
    real_skin = load_texture(REAL_SKIN_JPG)
    b = import_makehuman_obj(REAL_BASE_OBJ, target_paths=[FEMALE_TARGET], body_group_only=True)
    _, tf = normalize_avatar_orientation(b.mesh, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP)
    mh_body = apply_transform_to_mesh(split_head_and_body(b.mesh).body_mesh, tf)
    mh_upper, mh_lower = split_body_upper_lower(mh_body, waist_ratio=0.62)
    assert mh_upper.face_count + mh_lower.face_count == mh_body.face_count

    sl_upper = load_llm(SL_UPPER_LLM)
    sl_lower = load_llm(SL_LOWER_LLM)

    tex_1024 = {}
    for reg_name, mh_part, sl_part in [("upper", mh_upper, sl_upper), ("lower", mh_lower, sl_lower)]:
        _, f2i = compute_uv_islands(sl_part)
        _, isl_1024 = rasterize_theoretical_uv_mask(sl_part, 1024, supersample=2, face_to_island=f2i)
        _, isl_2048 = rasterize_theoretical_uv_mask(sl_part, 2048, supersample=1, face_to_island=f2i)

        pose = normalize_pose_to_sl(mh_part, sl_part, reg_name)
        eng = SurfaceCorrespondenceEngine(max_distance_m=0.06, max_normal_angle_deg=65.0, max_roundtrip_m=0.06)
        corr = eng.compute_correspondence(pose.normalized_mesh, sl_part, reg_name, enforce_lr_symmetry=True)

        assert corr.report.valid_coverage_ratio > 0.65
        lr_cross = sum(
            1
            for p in corr.projections
            if p.is_valid and abs(p.target_point[1]) > 0.03 and p.target_point[1] * p.projected_point[1] < -0.001
        )
        assert lr_cross == 0

        traces = build_face_trace_records(sl_part, pose.normalized_mesh, corr, f2i)
        assert len(traces) == sl_part.face_count

        valid_pairs = [(p.source_face_idx, p.target_face_idx) for p in corr.projections if p.is_valid]
        reg = UVMappingEngine().build_region_mapping(
            mh_part, sl_part.uvs, sl_part.face_uv_indices, valid_pairs, reg_name, skip_degenerate=True
        )
        mapping = UVMappingData(f"mh_{reg_name}", f"sl_{reg_name}", {reg_name: reg})

        r1024 = remap_texture(
            real_skin, mapping, reg_name, target_size=1024, supersample=2, padding_iterations=4,
            island_mask=isl_1024, keep_native_blank_transparent=True, enable_trace=True,
        )
        r2048 = remap_texture(
            real_skin, mapping, reg_name, target_size=2048, supersample=1, padding_iterations=4,
            island_mask=isl_2048, keep_native_blank_transparent=True, enable_trace=True,
        )
        assert r1024.pixel_trace_summary is not None and sum(r1024.pixel_trace_summary.values()) == 1024 * 1024
        assert r2048.pixel_trace_summary is not None and sum(r2048.pixel_trace_summary.values()) == 2048 * 2048
        assert abs(r1024.report.coverage_ratio - r2048.report.coverage_ratio) < 0.03
        tex_1024[reg_name] = r1024.remapped_texture

    # Waist seam fusion (Upper <-> Lower)
    u_waist_v = np.where(sl_upper.positions[:, 2] <= sl_upper.positions[:, 2].min() + 0.015)[0]
    l_waist_v = np.where(sl_lower.positions[:, 2] >= sl_lower.positions[:, 2].max() - 0.015)[0]
    n_w = min(len(u_waist_v), len(l_waist_v), 24)
    fused = fuse_neck_seam(
        tex_1024["upper"],
        tex_1024["lower"],
        np.clip(sl_upper.uvs[u_waist_v[:n_w]], 0.01, 0.99).astype(np.float32),
        np.clip(sl_lower.uvs[l_waist_v[:n_w]], 0.01, 0.99).astype(np.float32),
        fusion_strength=0.6,
        feather_width_px=8,
        protected_regions=[ProtectedUVRegion("chest_center", 0.40, 0.60, 0.40, 0.60)],
    )
    assert fused.report.after_mean_diff <= fused.report.before_mean_diff
