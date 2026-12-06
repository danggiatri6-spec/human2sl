"""Phase 3.1 Tests: Official Second Life .llm loader and UVMappingEngine validation on real SL data."""

from pathlib import Path

import numpy as np
import pytest

from human2sl.core.split_engine import split_head_and_body
from human2sl.core.texture_engine import create_checker_texture
from human2sl.core.texture_remap import remap_texture
from human2sl.core.uv_mapping import UVMappingData, UVMappingEngine, generate_uv_mapping_report
from human2sl.io.llm_loader import load_llm
from human2sl.io.makehuman_importer import import_makehuman_obj

SL_REF_DIR = Path("assets/reference/sl_avatar")
SL_HEAD_LLM = SL_REF_DIR / "head" / "avatar_head.llm"
SL_UPPER_LLM = SL_REF_DIR / "upper" / "avatar_upper_body.llm"
SL_LOWER_LLM = SL_REF_DIR / "lower" / "avatar_lower_body.llm"

MH_DATA = Path(r"C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data")
REAL_BASE_OBJ = MH_DATA / "3dobjs" / "base.obj"
FEMALE_TARGET = MH_DATA / "targets" / "macrodetails" / "african-female-young.target"


@pytest.mark.skipif(
    not (SL_HEAD_LLM.is_file() and SL_UPPER_LLM.is_file() and SL_LOWER_LLM.is_file()),
    reason="Official SL .llm reference files not present",
)
def test_load_official_sl_llm_meshes() -> None:
    head = load_llm(SL_HEAD_LLM)
    upper = load_llm(SL_UPPER_LLM)
    lower = load_llm(SL_LOWER_LLM)

    assert head.vertex_count == 1132 and head.face_count == 1844
    assert upper.vertex_count == 2211 and upper.face_count == 3688
    assert lower.vertex_count == 977 and lower.face_count == 1654
    for m in (head, upper, lower):
        assert m.has_uvs and m.has_normals
        assert np.all(m.uvs >= 0.0) and np.all(m.uvs <= 1.0)


@pytest.mark.skipif(
    not (SL_HEAD_LLM.is_file() and REAL_BASE_OBJ.is_file() and FEMALE_TARGET.is_file()),
    reason="SL head .llm or MakeHuman assets not present",
)
def test_uv_mapping_engine_processes_real_sl_head_target() -> None:
    sl_head = load_llm(SL_HEAD_LLM)
    bundle = import_makehuman_obj(REAL_BASE_OBJ, target_paths=[FEMALE_TARGET], body_group_only=True)
    mh_head = split_head_and_body(bundle.mesh).head_mesh

    # Align MH head (Y-up, +Z fwd) -> SL head (Z-up, +X fwd)
    mh_sl = np.stack([mh_head.positions[:, 2], -mh_head.positions[:, 0], mh_head.positions[:, 1]], axis=1)
    scale = (sl_head.positions.max(0) - sl_head.positions.min(0)) / np.maximum(mh_sl.max(0) - mh_sl.min(0), 1e-6)
    mh_aligned = (mh_sl - 0.5 * (mh_sl.min(0) + mh_sl.max(0))) * scale + 0.5 * (
        sl_head.positions.min(0) + sl_head.positions.max(0)
    )

    mh_tris = mh_aligned[mh_head.face_vertex_indices]
    mh_c = mh_tris.mean(axis=1)
    mh_n = np.cross(mh_tris[:, 1] - mh_tris[:, 0], mh_tris[:, 2] - mh_tris[:, 0])
    mh_n /= np.maximum(np.linalg.norm(mh_n, axis=1, keepdims=True), 1e-8)

    sl_tris = sl_head.positions[sl_head.face_vertex_indices]
    sl_c = sl_tris.mean(axis=1)
    sl_n = np.cross(sl_tris[:, 1] - sl_tris[:, 0], sl_tris[:, 2] - sl_tris[:, 0])
    sl_n /= np.maximum(np.linalg.norm(sl_n, axis=1, keepdims=True), 1e-8)

    dists = np.linalg.norm(sl_c[:, None, :] - mh_c[None, :, :], axis=2)
    masked = np.where((sl_n @ mh_n.T) > 0.2, dists, 1e9)
    best_mh = np.argmin(masked, axis=1)
    pairs = [(int(best_mh[i]), int(i)) for i in range(sl_head.face_count)]

    engine = UVMappingEngine()
    reg = engine.build_region_mapping(
        mh_head, sl_head.uvs, sl_head.face_uv_indices, pairs, "head", skip_degenerate=True
    )
    assert reg.mapped_face_count == 1840  # 1844 minus 4 degenerate official SL UV faces

    mapping = UVMappingData("mh_female_head", "sl_avatar_head_llm", {"head": reg})
    assert generate_uv_mapping_report(mapping).is_valid

    res = remap_texture(create_checker_texture(256, 16), mapping, "head", target_size=256, supersample=1, padding_iterations=2)
    assert res.report.coverage_ratio > 0.6
