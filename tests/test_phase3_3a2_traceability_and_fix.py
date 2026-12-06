"""Phase 3.3A.2 Tests: Per-face/pixel traceability, coverage attribution, and real skin regression."""

from pathlib import Path

import numpy as np
import pytest

from human2sl.core.coordinate_engine import (
    CoordinateSystem,
    apply_transform_to_mesh,
    normalize_avatar_orientation,
)
from human2sl.core.head_uv_diagnostics import (
    PixelSourceCategory,
    analyze_theoretical_sl_uv,
    build_face_trace_records,
    compute_uv_islands,
    rasterize_theoretical_uv_mask,
    summarize_face_traces_by_island,
)
from human2sl.core.models import MeshData, TextureData
from human2sl.core.pose_normalization import normalize_pose_to_sl
from human2sl.core.split_engine import split_head_and_body
from human2sl.core.surface_correspondence import SurfaceCorrespondenceEngine
from human2sl.core.texture_engine import load_texture
from human2sl.core.texture_remap import _sample_bilinear, remap_texture
from human2sl.core.texture_seam import ProtectedUVRegion, _build_protected_mask
from human2sl.core.uv_mapping import UVMappingData, UVMappingEngine
from human2sl.io.llm_loader import load_llm
from human2sl.io.makehuman_importer import import_makehuman_obj

SL_HEAD_LLM = Path("assets/reference/sl_avatar/head/avatar_head.llm")
MH_DATA = Path(r"C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data")
REAL_BASE_OBJ = MH_DATA / "3dobjs" / "base.obj"
FEMALE_TARGET = MH_DATA / "targets" / "macrodetails" / "african-female-young.target"
REAL_SKIN_JPG = Path(r"C:\Users\Administrator\3d-gen\public\assets\textures\skin_young_african_female.jpg")


def test_uv_v_axis_and_bilinear_boundary_clamping() -> None:
    # Top row (y=0) is red (v=1.0), bottom row (y=3) is blue (v=0.0)
    src = np.zeros((4, 4, 4), dtype=np.float32)
    src[0, :, :] = (255, 0, 0, 255)
    src[3, :, :] = (0, 0, 255, 255)

    # v=1.0 -> top row (red), v=0.0 -> bottom row (blue), out-of-bounds clamped
    sampled_top = _sample_bilinear(src, np.array([0.5, 1.5], dtype=np.float32), np.array([1.0, 1.5], dtype=np.float32))
    sampled_bot = _sample_bilinear(src, np.array([-0.5], dtype=np.float32), np.array([-0.2], dtype=np.float32))
    assert np.allclose(sampled_top[0, :3], [255, 0, 0], atol=1e-4)
    assert np.allclose(sampled_top[1, :3], [255, 0, 0], atol=1e-4)
    assert np.allclose(sampled_bot[0, :3], [0, 0, 255], atol=1e-4)


def test_pixel_trace_map_categories_and_protected_mask() -> None:
    mesh = MeshData(
        name="two_islands",
        positions=np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]],
            dtype=np.float32,
        ),
        uvs=np.array(
            [
                [0.1, 0.1], [0.4, 0.1], [0.1, 0.4], [0.4, 0.4],  # Island 0 (2 tris: face 0 mapped, face 1 unmapped)
                [0.6, 0.6], [0.9, 0.6], [0.6, 0.9],               # Island 1 (unmapped)
            ],
            dtype=np.float32,
        ),
        face_vertex_indices=np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]], dtype=np.int32),
        face_uv_indices=np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]], dtype=np.int32),
    )
    _, f2i = compute_uv_islands(mesh)
    _, isl_mask = rasterize_theoretical_uv_mask(mesh, 64, supersample=1, face_to_island=f2i)

    eng = UVMappingEngine()
    reg = eng.build_region_mapping(mesh, mesh.uvs, mesh.face_uv_indices, [(0, 0)], "head")
    mapping = UVMappingData("m", "t", {"head": reg})
    src = TextureData(np.full((32, 32, 4), (200, 100, 50, 255), dtype=np.uint8), "src")
    prot = np.zeros((64, 64), dtype=bool)
    prot[45:50, 10:15] = True

    res = remap_texture(
        src, mapping, "head", target_size=64, supersample=1, padding_iterations=3,
        island_mask=isl_mask, protected_mask=prot, keep_native_blank_transparent=True, enable_trace=True,
    )
    assert res.pixel_trace_map is not None and res.pixel_trace_summary is not None
    s = res.pixel_trace_summary
    assert sum(s.values()) == 64 * 64
    assert s["native_uv_blank"] > 0
    assert s["sampled_successfully"] > 0
    assert s["correspondence_invalid"] > 0  # Island 1 unmapped
    assert s["padding_pixel"] > 0
    assert s["protected_region"] == int(np.sum(prot))


@pytest.mark.skipif(
    not (SL_HEAD_LLM.is_file() and REAL_BASE_OBJ.is_file() and FEMALE_TARGET.is_file() and REAL_SKIN_JPG.is_file()),
    reason="Real MakeHuman skin/mesh or SL head .llm not present",
)
def test_real_head_skin_end_to_end_3_3a2_regression() -> None:
    sl_head = load_llm(SL_HEAD_LLM)
    theo = analyze_theoretical_sl_uv(sl_head)
    _, f2i = compute_uv_islands(sl_head)
    _, isl_1024 = rasterize_theoretical_uv_mask(sl_head, 1024, supersample=2, face_to_island=f2i)
    _, isl_2048 = rasterize_theoretical_uv_mask(sl_head, 2048, supersample=1, face_to_island=f2i)

    real_skin = load_texture(REAL_SKIN_JPG)
    b = import_makehuman_obj(REAL_BASE_OBJ, target_paths=[FEMALE_TARGET], body_group_only=True)
    _, tf = normalize_avatar_orientation(b.mesh, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP)
    mh_head = apply_transform_to_mesh(split_head_and_body(b.mesh).head_mesh, tf)

    pose_h = normalize_pose_to_sl(mh_head, sl_head, "head")
    eng = SurfaceCorrespondenceEngine(max_distance_m=0.04, max_normal_angle_deg=65.0, max_roundtrip_m=0.04)
    corr = eng.compute_correspondence(pose_h.normalized_mesh, sl_head, "head")

    # Outward normal fix achieves >95% valid correspondence and <6mm mean error without relaxing 40mm threshold
    assert corr.report.valid_coverage_ratio > 0.95
    assert corr.report.mean_error_m < 0.006
    assert corr.report.p95_error_m < 0.015
    assert corr.report.invalid_count > 0  # Invalid faces still explicitly marked invalid

    traces = build_face_trace_records(sl_head, pose_h.normalized_mesh, corr, f2i)
    assert len(traces) == sl_head.face_count
    isl_summary = summarize_face_traces_by_island(traces)
    assert len(isl_summary) == theo.uv_island_count

    valid_pairs = [(p.source_face_idx, p.target_face_idx) for p in corr.projections if p.is_valid]
    reg = UVMappingEngine().build_region_mapping(
        mh_head, sl_head.uvs, sl_head.face_uv_indices, valid_pairs, "head", skip_degenerate=True
    )
    mapping = UVMappingData("mh_real", "sl_head", {"head": reg})
    prot_1024 = _build_protected_mask(1024, 1024, [ProtectedUVRegion("face", 0.30, 0.70, 0.35, 0.72)])
    prot_2048 = _build_protected_mask(2048, 2048, [ProtectedUVRegion("face", 0.30, 0.70, 0.35, 0.72)])

    res_1024 = remap_texture(
        real_skin, mapping, "head", target_size=1024, supersample=2, padding_iterations=6,
        island_mask=isl_1024, protected_mask=prot_1024, keep_native_blank_transparent=True, enable_trace=True,
    )
    res_2048 = remap_texture(
        real_skin, mapping, "head", target_size=2048, supersample=1, padding_iterations=8,
        island_mask=isl_2048, protected_mask=prot_2048, keep_native_blank_transparent=True, enable_trace=True,
    )
    assert res_1024.report.coverage_ratio > 0.75
    assert res_2048.report.coverage_ratio > 0.75
    assert abs(res_1024.report.coverage_ratio - res_2048.report.coverage_ratio) < 0.02
    assert res_1024.pixel_trace_summary is not None
    assert sum(res_1024.pixel_trace_summary.values()) == 1024 * 1024
