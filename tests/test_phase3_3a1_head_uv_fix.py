"""Phase 3.3A.1 Tests: Theoretical SL UV, Islands, Invalid Classification, and Island-Safe Padding."""

from pathlib import Path

import numpy as np
import pytest

from human2sl.core.head_uv_diagnostics import (
    analyze_theoretical_sl_uv,
    classify_invalid_faces,
    compute_uv_islands,
    rasterize_theoretical_uv_mask,
)
from human2sl.core.models import MeshData, TextureData
from human2sl.core.surface_correspondence import SurfaceCorrespondenceEngine, validate_correspondence
from human2sl.core.texture_remap import remap_texture
from human2sl.core.uv_mapping import UVMappingData, UVMappingEngine
from human2sl.io.llm_loader import load_llm
from human2sl.logging_config import ValidationError

SL_HEAD_LLM = Path("assets/reference/sl_avatar/head/avatar_head.llm")


@pytest.mark.skipif(not SL_HEAD_LLM.is_file(), reason="Official SL head .llm not present")
def test_official_sl_head_theoretical_uv_and_islands() -> None:
    sl_head = load_llm(SL_HEAD_LLM)
    theo = analyze_theoretical_sl_uv(sl_head)

    assert theo.total_faces == 1844
    assert len(theo.degenerate_uv_faces) == 4
    assert theo.valid_uv_faces == 1840
    assert theo.uv_island_count == 20
    assert sum(theo.island_sizes) == 1844
    assert 0.50 < theo.coverage_1024_ss1 < 0.85
    assert theo.coverage_1024_ss2 >= theo.coverage_1024_ss1
    assert theo.coverage_2048_ss1 == pytest.approx(theo.coverage_1024_ss1, abs=0.01)
    assert theo.overlap_ratio >= 0.0


def test_padding_does_not_cross_islands_and_keeps_blank_transparent() -> None:
    # Two separate UV islands (left and right) with a 2-pixel gap between them
    mesh = MeshData(
        name="two_islands",
        positions=np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]],
            dtype=np.float32,
        ),
        uvs=np.array(
            [
                [0.1, 0.1], [0.4, 0.1], [0.1, 0.4],  # Island 0 (left)
                [0.6, 0.6], [0.9, 0.6], [0.6, 0.9],  # Island 1 (right)
            ],
            dtype=np.float32,
        ),
        face_vertex_indices=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
        face_uv_indices=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
    )
    islands, face_to_isl = compute_uv_islands(mesh)
    assert len(islands) == 2

    _, isl_mask = rasterize_theoretical_uv_mask(mesh, 64, supersample=1, face_to_island=face_to_isl)
    eng = UVMappingEngine()
    # Map ONLY island 0, leave island 1 unmapped
    reg = eng.build_region_mapping(mesh, mesh.uvs, mesh.face_uv_indices, [(0, 0)], "head")
    mapping = UVMappingData("two_islands", "two_islands", {"head": reg})

    src = TextureData(np.full((32, 32, 4), (255, 50, 50, 255), dtype=np.uint8), "red")
    prot = np.zeros((64, 64), dtype=bool)
    prot[5:15, 5:15] = True

    res = remap_texture(
        src,
        mapping,
        "head",
        target_size=64,
        supersample=1,
        padding_iterations=6,
        island_mask=isl_mask,
        protected_mask=prot,
        keep_native_blank_transparent=True,
    )
    px = res.remapped_texture.pixels
    # Native blank (island_mask < 0) must stay 100% transparent
    assert np.all(px[isl_mask < 0, 3] == 0)
    # Island 1 (unmapped) must NOT receive padding from Island 0
    assert np.all(px[isl_mask == 1, 3] == 0)


def test_invalid_face_classification_and_rejection() -> None:
    src = MeshData(
        name="src",
        positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        uvs=np.array([[0.1, 0.1], [0.5, 0.1], [0.1, 0.5]], dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2]], dtype=np.int32),
        face_uv_indices=np.array([[0, 1, 2]], dtype=np.int32),
    )
    tgt = MeshData(
        name="tgt",
        positions=np.array([[0, 0, 0.5], [1, 0, 0.5], [0, 1, 0.5]], dtype=np.float32),
        uvs=np.array([[0.1, 0.1], [0.5, 0.1], [0.1, 0.5]], dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2]], dtype=np.int32),
        face_uv_indices=np.array([[0, 1, 2]], dtype=np.int32),
    )
    corr = SurfaceCorrespondenceEngine(max_distance_m=0.05).compute_correspondence(src, tgt, "head")
    recs, counts = classify_invalid_faces(tgt, corr)
    assert len(recs) == 1
    assert counts["B_surface_correspondence_failed"] == 1
    with pytest.raises(ValidationError):
        validate_correspondence(corr)
