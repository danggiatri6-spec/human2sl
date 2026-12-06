"""Phase 3 Tests: UV Mapping Engine, Texture Remapping Engine, and Seam Fusion Engine."""

from pathlib import Path

import numpy as np
import pytest

from human2sl.core.mesh_engine import load_obj
from human2sl.core.models import MeshData, TextureData
from human2sl.core.split_engine import split_head_and_body
from human2sl.core.texture_engine import create_checker_texture, save_texture
from human2sl.core.texture_remap import remap_texture
from human2sl.core.texture_seam import ProtectedUVRegion, fuse_neck_seam
from human2sl.core.uv_mapping import (
    UVMappingData,
    UVMappingEngine,
    generate_uv_mapping_report,
    map_source_uv_to_target,
    validate_uv_mapping,
)
from human2sl.logging_config import ValidationError

FIXTURE_OBJ = Path(__file__).parent / "fixtures" / "sample_head.obj"


def _make_two_tri_mesh() -> MeshData:
    return MeshData(
        name="quad",
        positions=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32),
        uvs=np.array([[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]], dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        face_uv_indices=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
    )


def test_single_triangle_barycentric_mapping() -> None:
    mesh = _make_two_tri_mesh()
    tgt_uvs = np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], dtype=np.float32)
    tgt_fuv = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)

    engine = UVMappingEngine()
    reg = engine.build_region_mapping(mesh, tgt_uvs, tgt_fuv, [(0, 0)], "head")
    mapping = UVMappingData(source_name="quad", target_spec_name="test", regions={"head": reg})
    validate_uv_mapping(mapping)

    u, v = map_source_uv_to_target(mapping, "head", 0, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
    assert u == pytest.approx(0.6, abs=1e-5)
    assert v == pytest.approx(0.4, abs=1e-5)


def test_multi_triangle_continuous_mapping_and_seam_edges() -> None:
    mesh = _make_two_tri_mesh()
    tgt_uvs = np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], dtype=np.float32)
    tgt_fuv = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)

    engine = UVMappingEngine()
    reg = engine.build_region_mapping(mesh, tgt_uvs, tgt_fuv, [(0, 0), (1, 1)], "head")
    assert reg.mapped_face_count == 2
    assert reg.unmapped_source_faces == []
    # Shared diagonal edge appears twice; 4 outer boundary edges appear once
    assert reg.seam_edge_count == 4


def test_uv_overlap_detection() -> None:
    mesh = _make_two_tri_mesh()
    # Map both source triangles onto overlapping target triangles
    tgt_uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], dtype=np.float32)
    tgt_fuv = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32)

    engine = UVMappingEngine()
    reg = engine.build_region_mapping(mesh, tgt_uvs, tgt_fuv, [(0, 0), (1, 1)], "head")
    assert reg.overlap_ratio > 0.8


def test_uv_hole_detection() -> None:
    mesh = _make_two_tri_mesh()
    # Two separated islands leave an unmapped gap inside bounding box
    tgt_uvs = np.array(
        [
            [0.1, 0.1], [0.3, 0.1], [0.2, 0.3],
            [0.7, 0.7], [0.9, 0.7], [0.8, 0.9],
        ],
        dtype=np.float32,
    )
    tgt_fuv = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)

    engine = UVMappingEngine()
    reg = engine.build_region_mapping(mesh, tgt_uvs, tgt_fuv, [(0, 0), (1, 1)], "head")
    mapping = UVMappingData(source_name="quad", target_spec_name="holes", regions={"head": reg})
    src_tex = create_checker_texture(64, 8)
    res = remap_texture(src_tex, mapping, "head", target_size=128, supersample=1, padding_iterations=2)
    assert res.report.hole_pixel_count > 0
    assert np.any(res.hole_mask)


def test_invalid_uv_coordinates_and_mapping_inputs_rejected() -> None:
    mesh = _make_two_tri_mesh()
    engine = UVMappingEngine()

    # Out-of-range target UV (> 1.0)
    bad_uvs = np.array([[0.2, 0.2], [1.5, 0.2], [0.8, 0.8]], dtype=np.float32)
    bad_fuv = np.array([[0, 1, 2]], dtype=np.int32)
    reg = engine.build_region_mapping(mesh, bad_uvs, bad_fuv, [(0, 0)], "head")
    mapping = UVMappingData(source_name="quad", target_spec_name="bad", regions={"head": reg})
    with pytest.raises(ValidationError):
        validate_uv_mapping(mapping, strict_unit_square=True)

    # Degenerate target UV triangle
    degen_uvs = np.array([[0.1, 0.1], [0.5, 0.1], [0.9, 0.1]], dtype=np.float32)
    with pytest.raises(ValidationError):
        engine.build_region_mapping(mesh, degen_uvs, bad_fuv, [(0, 0)], "head")

    # Empty mapping rejected
    with pytest.raises(ValidationError):
        validate_uv_mapping(UVMappingData(source_name="x", target_spec_name="y"))


def test_1024_and_2048_output_and_resolution_consistency() -> None:
    mesh = _make_two_tri_mesh()
    tgt_uvs = np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], dtype=np.float32)
    tgt_fuv = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)

    engine = UVMappingEngine()
    reg_head = engine.build_region_mapping(mesh, tgt_uvs, tgt_fuv, [(0, 0), (1, 1)], "head")
    reg_body = engine.build_region_mapping(mesh, tgt_uvs, tgt_fuv, [(0, 0), (1, 1)], "body")
    mapping = UVMappingData(
        source_name="quad",
        target_spec_name="synthetic_nl",
        regions={"head": reg_head, "body": reg_body},
    )
    rep = generate_uv_mapping_report(mapping)
    assert rep.is_valid

    # Smooth synthetic gradient texture to verify bilinear resampling & resolution consistency
    grad = np.zeros((128, 128, 4), dtype=np.uint8)
    grad[..., 0] = np.linspace(0, 255, 128, dtype=np.uint8)[None, :]
    grad[..., 1] = np.linspace(0, 255, 128, dtype=np.uint8)[:, None]
    grad[..., 2] = 128
    grad[..., 3] = 255
    src_tex = TextureData(pixels=grad, name="synthetic_gradient")

    res_1024 = remap_texture(src_tex, mapping, "head", target_size=1024, supersample=1, padding_iterations=2)
    res_2048 = remap_texture(src_tex, mapping, "head", target_size=2048, supersample=1, padding_iterations=2)
    res_body_1024 = remap_texture(src_tex, mapping, "body", target_size=1024, supersample=1, padding_iterations=2)

    assert res_1024.remapped_texture.width == 1024 and res_1024.remapped_texture.height == 1024
    assert res_2048.remapped_texture.width == 2048 and res_2048.remapped_texture.height == 2048
    assert res_body_1024.remapped_texture.width == 1024

    # Same mapping at 1024 and 2048 yields consistent coverage and center color
    assert res_1024.report.coverage_ratio == pytest.approx(res_2048.report.coverage_ratio, abs=0.01)
    c_1024 = res_1024.remapped_texture.pixels[512, 512, :3].astype(np.float32)
    c_2048 = res_2048.remapped_texture.pixels[1024, 1024, :3].astype(np.float32)
    assert np.allclose(c_1024, c_2048, atol=3.0)


def test_seam_fusion_reduces_diff_preserves_backups_and_protected_regions() -> None:
    # Create synthetic head (reddish neck) and body (bluish neck) textures
    head_px = np.full((128, 128, 4), (220, 120, 100, 255), dtype=np.uint8)
    body_px = np.full((128, 128, 4), (100, 140, 220, 255), dtype=np.uint8)
    # Paint distinctive eye & mouth pixels in head_px that must remain untouched
    head_px[30:40, 30:45] = (10, 20, 240, 255)  # eye
    head_px[80:90, 50:70] = (240, 20, 40, 255)  # mouth

    head_tex = TextureData(pixels=head_px, name="synth_head")
    body_tex = TextureData(pixels=body_px, name="synth_body")

    # Seam UVs along bottom/neck edge (near v=0.25) and overlapping near protected eye box
    head_seam_uvs = np.array([[0.3, 0.25], [0.5, 0.25], [0.7, 0.25]], dtype=np.float32)
    body_seam_uvs = np.array([[0.3, 0.75], [0.5, 0.75], [0.7, 0.75]], dtype=np.float32)

    protected = [
        ProtectedUVRegion("left_eye", u_min=0.20, u_max=0.40, v_min=0.65, v_max=0.80),
        ProtectedUVRegion("mouth", u_min=0.35, u_max=0.60, v_min=0.28, v_max=0.40),
    ]

    fused = fuse_neck_seam(
        head_tex,
        body_tex,
        head_seam_uvs,
        body_seam_uvs,
        fusion_strength=0.8,
        feather_width_px=10,
        protected_regions=protected,
    )

    assert fused.report.before_mean_diff > 100.0
    assert fused.report.after_mean_diff < fused.report.before_mean_diff * 0.3
    assert np.array_equal(fused.head_backup.pixels, head_px)
    assert np.array_equal(fused.body_backup.pixels, body_px)
    # Protected eye & mouth pixels strictly unchanged
    assert np.array_equal(fused.head_texture.pixels[30:40, 30:45], head_px[30:40, 30:45])
    assert np.array_equal(fused.head_texture.pixels[80:90, 50:70], head_px[80:90, 50:70])
    assert fused.comparison_image.width == 256


def test_sample_head_split_and_synthetic_remap_visuals(tmp_path: Path) -> None:
    mesh = load_obj(FIXTURE_OBJ)
    split = split_head_and_body(mesh)
    engine = UVMappingEngine()

    # Non-linear target UV warp for verification (not a uniform scale)
    h_tgt_uvs = np.clip(split.head_mesh.uvs ** 1.15, 0.02, 0.98).astype(np.float32)
    b_tgt_uvs = np.clip(split.body_mesh.uvs * 0.85 + 0.08, 0.02, 0.98).astype(np.float32)

    h_pairs = [(i, i) for i in range(split.head_mesh.face_count)]
    b_pairs = [(i, i) for i in range(split.body_mesh.face_count)]

    h_reg = engine.build_region_mapping(split.head_mesh, h_tgt_uvs, split.head_mesh.face_uv_indices, h_pairs, "head")
    b_reg = engine.build_region_mapping(split.body_mesh, b_tgt_uvs, split.body_mesh.face_uv_indices, b_pairs, "body")
    mapping = UVMappingData(source_name="sample_head", target_spec_name="synthetic_warp", regions={"head": h_reg, "body": b_reg})

    src_tex = create_checker_texture(256, 16)
    h_res = remap_texture(src_tex, mapping, "head", target_size=256, supersample=2, padding_iterations=3)
    b_res = remap_texture(src_tex, mapping, "body", target_size=256, supersample=2, padding_iterations=3)

    out_h = save_texture(h_res.remapped_texture, tmp_path / "head_remapped.png")
    out_b = save_texture(b_res.remapped_texture, tmp_path / "body_remapped.png")
    assert out_h.is_file() and out_b.is_file()
