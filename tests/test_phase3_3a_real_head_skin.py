"""Phase 3.3A Tests: Real MakeHuman -> SL Head Skin Texture Conversion."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from human2sl.core.coordinate_engine import (
    CoordinateSystem,
    apply_transform_to_mesh,
    normalize_avatar_orientation,
)
from human2sl.core.models import TextureData
from human2sl.core.pose_normalization import normalize_pose_to_sl
from human2sl.core.split_engine import split_head_and_body
from human2sl.core.surface_correspondence import SurfaceCorrespondenceEngine, validate_correspondence
from human2sl.core.texture_engine import load_texture, save_texture
from human2sl.core.texture_remap import remap_texture
from human2sl.core.texture_seam import ProtectedUVRegion, fuse_neck_seam
from human2sl.core.uv_mapping import UVMappingData, UVMappingEngine, validate_uv_mapping
from human2sl.io.llm_loader import load_llm
from human2sl.io.makehuman_importer import import_makehuman_obj
from human2sl.logging_config import ValidationError

SL_HEAD_LLM = Path("assets/reference/sl_avatar/head/avatar_head.llm")
MH_DATA = Path(r"C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data")
REAL_BASE_OBJ = MH_DATA / "3dobjs" / "base.obj"
FEMALE_TARGET = MH_DATA / "targets" / "macrodetails" / "african-female-young.target"
REAL_SKIN_JPG = Path(r"C:\Users\Administrator\3d-gen\public\assets\textures\skin_young_african_female.jpg")


@pytest.mark.skipif(
    not (SL_HEAD_LLM.is_file() and REAL_BASE_OBJ.is_file() and FEMALE_TARGET.is_file() and REAL_SKIN_JPG.is_file()),
    reason="Real MakeHuman skin/mesh or SL head .llm not present",
)
def test_real_head_skin_conversion_1024_2048_and_seam_protection(tmp_path: Path) -> None:
    real_skin = load_texture(REAL_SKIN_JPG)
    assert real_skin.width == 2048 and real_skin.height == 2048

    b = import_makehuman_obj(REAL_BASE_OBJ, target_paths=[FEMALE_TARGET], body_group_only=True)
    _, tf = normalize_avatar_orientation(b.mesh, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP)
    mh_head = apply_transform_to_mesh(split_head_and_body(b.mesh).head_mesh, tf)
    sl_head = load_llm(SL_HEAD_LLM)

    pose_h = normalize_pose_to_sl(mh_head, sl_head, "head")
    assert len(pose_h.landmark_names) >= 14

    eng = SurfaceCorrespondenceEngine(max_distance_m=0.04, max_normal_angle_deg=65.0, max_roundtrip_m=0.04)
    corr = eng.compute_correspondence(pose_h.normalized_mesh, sl_head, "head")
    assert corr.report.valid_count > 1400
    assert corr.report.invalid_count > 0

    valid_pairs = [(p.source_face_idx, p.target_face_idx) for p in corr.projections if p.is_valid]
    uv_eng = UVMappingEngine()
    reg = uv_eng.build_region_mapping(
        mh_head, sl_head.uvs, sl_head.face_uv_indices, valid_pairs, "head", skip_degenerate=True
    )
    mapping = UVMappingData("mh_real_head", "sl_avatar_head_llm", {"head": reg})
    validate_uv_mapping(mapping, strict_unit_square=True)

    # Remap 1024 (with 2x2 AA) and 2048 (same UVMappingData)
    res_1024 = remap_texture(real_skin, mapping, "head", target_size=1024, supersample=2, padding_iterations=4)
    res_2048 = remap_texture(real_skin, mapping, "head", target_size=2048, supersample=1, padding_iterations=4)
    assert res_1024.report.mapped_pixel_count > 500000
    assert res_2048.report.mapped_pixel_count > 2000000
    assert res_1024.report.hole_pixel_count >= 0

    # Seam fusion with protected eye/nose/mouth box
    z_min = float(sl_head.positions[:, 2].min())
    neck_v = np.where(sl_head.positions[:, 2] <= z_min + 0.015)[0]
    neck_uvs = np.clip(sl_head.uvs[neck_v], 0.01, 0.99).astype(np.float32)
    ref_body = TextureData(np.full((1024, 1024, 4), (95, 65, 50, 255), dtype=np.uint8), "ref_body")
    prot = [ProtectedUVRegion("face_center", u_min=0.30, u_max=0.70, v_min=0.35, v_max=0.72)]

    fused = fuse_neck_seam(
        res_1024.remapped_texture,
        ref_body,
        neck_uvs,
        neck_uvs,
        fusion_strength=0.6,
        feather_width_px=8,
        protected_regions=prot,
    )
    assert fused.report.after_mean_diff < fused.report.before_mean_diff
    # Verify protected center face pixels are 100% unchanged
    y0, y1 = int((1.0 - 0.72) * 1023) + 2, int((1.0 - 0.35) * 1023) - 2
    x0, x1 = int(0.30 * 1023) + 2, int(0.70 * 1023) - 2
    assert np.array_equal(
        fused.head_texture.pixels[y0:y1, x0:x1],
        fused.head_backup.pixels[y0:y1, x0:x1],
    )

    out_1024 = save_texture(fused.head_texture, tmp_path / "sl_head_1024.png")
    out_2048 = save_texture(res_2048.remapped_texture, tmp_path / "sl_head_2048.png")
    with Image.open(out_1024) as im1:
        assert im1.size == (1024, 1024) and im1.mode == "RGBA"
    with Image.open(out_2048) as im2:
        assert im2.size == (2048, 2048) and im2.mode == "RGBA"


def test_uv_out_of_bounds_and_invalid_correspondence_rejected() -> None:
    if not SL_HEAD_LLM.is_file():
        pytest.skip("Official SL head .llm not present")
    sl_head = load_llm(SL_HEAD_LLM)
    bad_uvs = sl_head.uvs.copy()
    bad_uvs[int(sl_head.face_uv_indices[0, 0])] = (1.5, -0.2)
    eng = UVMappingEngine()
    reg = eng.build_region_mapping(
        sl_head, bad_uvs, sl_head.face_uv_indices, [(0, 0)], "head", skip_degenerate=True
    )
    with pytest.raises(ValidationError):
        validate_uv_mapping(UVMappingData("a", "b", {"head": reg}), strict_unit_square=True)

    # Impossible distance threshold rejects correspondence
    s_eng = SurfaceCorrespondenceEngine(max_distance_m=1e-6, max_normal_angle_deg=1.0)
    shifted = apply_transform_to_mesh(
        sl_head,
        normalize_avatar_orientation(sl_head, CoordinateSystem.SL_Z_UP, CoordinateSystem.SL_Z_UP)[1],
    )
    corr = s_eng.compute_correspondence(shifted, sl_head, "head")
    with pytest.raises(ValidationError):
        validate_correspondence(corr, max_mean_error_m=1e-6, max_invalid_ratio=0.0)
