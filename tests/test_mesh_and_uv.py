"""Tests for Mesh Engine and UV Engine."""

from pathlib import Path

import numpy as np
import pytest

from human2sl.core.mesh_engine import load_obj, save_obj
from human2sl.core.models import MeshData
from human2sl.core.uv_engine import analyze_uv_stats, extract_uv_map, render_uv_layout_image
from human2sl.logging_config import AssetLoadError, ValidationError

FIXTURE_OBJ = Path(__file__).parent / "fixtures" / "sample_head.obj"


def test_load_sample_obj_preserves_geometry_and_uvs() -> None:
    mesh = load_obj(FIXTURE_OBJ)
    assert mesh.name == "sample_head"
    assert mesh.vertex_count == 13
    # 8 quads (16 tris) + 4 tris = 20 triangles
    assert mesh.face_count == 20
    assert mesh.has_uvs
    assert mesh.has_normals
    bmin, bmax = mesh.bounding_box()
    assert bmin[1] == pytest.approx(0.0)
    assert bmax[1] == pytest.approx(0.9)


def test_save_and_reload_obj_roundtrip(tmp_path: Path) -> None:
    mesh = load_obj(FIXTURE_OBJ)
    out = save_obj(mesh, tmp_path / "roundtrip.obj")
    reloaded = load_obj(out)
    assert reloaded.vertex_count == mesh.vertex_count
    assert reloaded.face_count == mesh.face_count
    assert reloaded.has_uvs


def test_load_missing_obj_raises() -> None:
    with pytest.raises(AssetLoadError):
        load_obj("non_existent_model.obj")


def test_mesh_validation_catches_bad_index() -> None:
    bad = MeshData(
        name="bad",
        positions=np.zeros((3, 3), dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 99]], dtype=np.int32),
    )
    with pytest.raises(ValidationError):
        bad.validate()


def test_uv_extract_stats_and_render() -> None:
    mesh = load_obj(FIXTURE_OBJ)
    uv_map = extract_uv_map(mesh)
    stats = analyze_uv_stats(uv_map)
    assert stats.uv_count == 16
    assert stats.face_count == 20
    assert stats.out_of_unit_square_count == 0

    preview = render_uv_layout_image(uv_map, size=256)
    assert preview.width == 256
    assert preview.height == 256
    assert preview.channels == 4
