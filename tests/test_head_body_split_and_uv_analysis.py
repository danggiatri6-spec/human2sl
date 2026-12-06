"""Tests for Head/Body Split Engine and UV Analysis Engine (including real MakeHuman models)."""

from pathlib import Path

import numpy as np
import pytest

from human2sl.core.mesh_engine import load_obj
from human2sl.core.split_engine import recombine_head_and_body, split_head_and_body
from human2sl.core.uv_analysis import (
    analyze_split_uvs,
    format_uv_analysis_report,
    render_head_body_uv_map,
)
from human2sl.io.makehuman_importer import import_makehuman_obj

FIXTURE_OBJ = Path(__file__).parent / "fixtures" / "sample_head.obj"
MH_DATA = Path(r"C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data")
REAL_BASE_OBJ = MH_DATA / "3dobjs" / "base.obj"
FEMALE_TARGET = MH_DATA / "targets" / "macrodetails" / "african-female-young.target"
MALE_TARGET = MH_DATA / "targets" / "macrodetails" / "african-male-young.target"


def test_split_and_uv_analysis_on_sample_head() -> None:
    mesh = load_obj(FIXTURE_OBJ)
    split = split_head_and_body(mesh)

    assert split.head_mesh.face_count + split.body_mesh.face_count == mesh.face_count
    assert split.head_mesh.has_uvs
    assert split.body_mesh.has_uvs
    assert split.neck_boundary.boundary_vertex_count > 0

    recombined = recombine_head_and_body(split)
    assert recombined.face_count == mesh.face_count

    report = analyze_split_uvs(split, raster_size=128)
    assert report.overall.effective_pixels_2048 >= report.overall.effective_pixels_1024
    assert report.head_pixel_share + report.body_pixel_share == pytest.approx(1.0, abs=1e-4)

    img = render_head_body_uv_map(split, size=256)
    assert img.width == 256 and img.height == 256
    assert "Head" in format_uv_analysis_report(report)


@pytest.mark.skipif(
    not (REAL_BASE_OBJ.is_file() and FEMALE_TARGET.is_file() and MALE_TARGET.is_file()),
    reason="Real MakeHuman female/male assets not present on disk",
)
@pytest.mark.parametrize("gender,target_path", [("female", FEMALE_TARGET), ("male", MALE_TARGET)])
def test_real_makehuman_female_and_male_split_and_uv(gender: str, target_path: Path) -> None:
    bundle = import_makehuman_obj(
        REAL_BASE_OBJ,
        mhmat_path=MH_DATA / "skins" / "default.mhmat",
        target_paths=[target_path],
        body_group_only=True,
    )
    mesh = bundle.mesh
    assert mesh.vertex_count > 10000
    assert mesh.face_count > 10000
    assert mesh.has_uvs
    assert target_path.stem in bundle.applied_targets

    split = split_head_and_body(mesh)
    assert split.head_mesh.face_count > 500
    assert split.body_mesh.face_count > 5000
    assert split.head_mesh.face_count + split.body_mesh.face_count == mesh.face_count
    assert split.head_mesh.has_uvs
    assert split.body_mesh.has_uvs

    # Verify neck seam vertices match identically in 3D space
    assert split.neck_boundary.boundary_vertex_count >= 16
    head_seam_pts = split.head_mesh.positions[split.neck_boundary.head_vertex_indices]
    body_seam_pts = split.body_mesh.positions[split.neck_boundary.body_vertex_indices]
    assert np.allclose(head_seam_pts, body_seam_pts, atol=1e-6)

    # Verify recombination preserves total faces and bounding box
    recombined = recombine_head_and_body(split)
    assert recombined.face_count == mesh.face_count
    orig_min, orig_max = mesh.bounding_box()
    rec_min, rec_max = recombined.bounding_box()
    assert np.allclose(orig_min, rec_min, atol=1e-5)
    assert np.allclose(orig_max, rec_max, atol=1e-5)

    # Verify 1024 and 2048 UV pixel density analysis
    report = analyze_split_uvs(split, raster_size=256)
    assert report.overall.utilization_ratio > 0.1
    assert report.overall.effective_pixels_2048 > report.overall.effective_pixels_1024
    assert report.head is not None and report.body is not None
    assert report.head.pixel_density_2048_per_unit2 > report.head.pixel_density_1024_per_unit2
    assert report.head_pixel_share + report.body_pixel_share == pytest.approx(1.0, abs=1e-4)
