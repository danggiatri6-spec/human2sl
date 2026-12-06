"""Phase 3.2 Tests: Coordinate Engine, Landmarks, Pose Normalization, and Surface Correspondence."""

from pathlib import Path

import numpy as np
import pytest

from human2sl.core.coordinate_engine import (
    CoordinateSystem,
    apply_transform_to_mesh,
    convert_coordinate_system,
    normalize_avatar_orientation,
    validate_coordinate_transform,
)
from human2sl.core.landmarks import (
    extract_geometric_landmarks,
    merge_manual_landmarks,
)
from human2sl.core.models import MeshData
from human2sl.core.pose_normalization import normalize_pose_to_sl
from human2sl.core.split_engine import split_head_and_body
from human2sl.core.surface_correspondence import (
    SurfaceCorrespondenceEngine,
    _closest_point_on_triangle,
    validate_correspondence,
)
from human2sl.io.llm_loader import load_llm
from human2sl.io.makehuman_importer import import_makehuman_obj
from human2sl.logging_config import ValidationError

FIXTURE_OBJ = Path(__file__).parent / "fixtures" / "sample_head.obj"
SL_HEAD_LLM = Path("assets/reference/sl_avatar/head/avatar_head.llm")
SL_UPPER_LLM = Path("assets/reference/sl_avatar/upper/avatar_upper_body.llm")
MH_DATA = Path(r"C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data")
REAL_BASE_OBJ = MH_DATA / "3dobjs" / "base.obj"
FEMALE_TARGET = MH_DATA / "targets" / "macrodetails" / "african-female-young.target"


def test_coordinate_system_reversibility_and_orientation() -> None:
    from human2sl.core.mesh_engine import load_obj

    mesh = load_obj(FIXTURE_OBJ)
    orig_pos = mesh.positions.copy()

    converted, tf1 = convert_coordinate_system(
        mesh, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP
    )
    assert validate_coordinate_transform(mesh, tf1) < 1e-5
    # Original mesh must remain untouched
    assert np.array_equal(mesh.positions, orig_pos)
    assert not np.array_equal(converted.positions, orig_pos)

    normed, tf2 = normalize_avatar_orientation(
        mesh, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP, ground_to_zero=True
    )
    assert validate_coordinate_transform(mesh, tf2) < 1e-5
    assert normed.positions[:, 2].min() == pytest.approx(0.0, abs=1e-5)


def test_landmark_extraction_and_manual_merge() -> None:
    if not SL_HEAD_LLM.is_file():
        pytest.skip("Official SL head .llm not present")
    sl_head = load_llm(SL_HEAD_LLM)
    lm = extract_geometric_landmarks(sl_head, "head", CoordinateSystem.SL_Z_UP)
    assert "crown" in lm.points and "nose_tip" in lm.points and "chin" in lm.points
    assert "left_eye_center" in lm.unreliable_landmarks

    merged = merge_manual_landmarks(
        lm, {"left_eye_center": np.array([0.08, 0.03, 1.77], dtype=np.float32)}
    )
    assert merged.points["left_eye_center"].confidence == 1.0
    assert "left_eye_center" not in merged.unreliable_landmarks


def test_triangle_closest_point_projection_and_barycentric() -> None:
    a = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    c = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    p = np.array([0.25, 0.25, 0.5], dtype=np.float32)

    cpt, bary = _closest_point_on_triangle(p, a, b, c)
    assert np.allclose(cpt, [0.25, 0.25, 0.0], atol=1e-5)
    assert sum(bary) == pytest.approx(1.0, abs=1e-5)
    assert bary[0] == pytest.approx(0.5, abs=1e-5)
    assert bary[1] == pytest.approx(0.25, abs=1e-5)
    assert bary[2] == pytest.approx(0.25, abs=1e-5)


def test_normal_constraint_rejects_backface_mismatch() -> None:
    # Source face points +Z; Target face points -Z (180 deg opposite)
    src = MeshData(
        name="src",
        positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2]], dtype=np.int32),
    )
    tgt = MeshData(
        name="tgt",
        positions=np.array([[0, 0, 0.001], [0, 1, 0.001], [1, 0, 0.001]], dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2]], dtype=np.int32),
    )
    eng = SurfaceCorrespondenceEngine(max_distance_m=0.1, max_normal_angle_deg=60.0)
    corr = eng.compute_correspondence(src, tgt, "head")
    assert corr.report.valid_count == 0
    assert corr.projections[0].invalid_reason == "normal_mismatch"
    with pytest.raises(ValidationError):
        validate_correspondence(corr)


def test_high_error_region_marked_invalid_and_rejected() -> None:
    src = MeshData(
        name="src",
        positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2]], dtype=np.int32),
    )
    # Target face is 0.5m away -> exceeds max_distance_m=0.05
    tgt = MeshData(
        name="tgt",
        positions=np.array([[0, 0, 0.5], [1, 0, 0.5], [0, 1, 0.5]], dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2]], dtype=np.int32),
    )
    eng = SurfaceCorrespondenceEngine(max_distance_m=0.05, max_normal_angle_deg=65.0)
    corr = eng.compute_correspondence(src, tgt, "head")
    assert corr.report.valid_count == 0
    assert corr.projections[0].invalid_reason == "distance_exceeded"
    assert corr.invalid_face_indices == [0]


def test_roundtrip_consistency_rejects_ambiguous_projection() -> None:
    # Source is a large triangle; Target has two faces where second face is far from projection
    src = MeshData(
        name="src",
        positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2]], dtype=np.int32),
    )
    tgt = MeshData(
        name="tgt",
        positions=np.array([[0, 0, 0.01], [1, 0, 0.01], [0, 1, 0.01]], dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2]], dtype=np.int32),
    )
    # Strictly tiny max_roundtrip_m=0.005 rejects 0.01m offset
    eng = SurfaceCorrespondenceEngine(max_distance_m=0.05, max_roundtrip_m=0.005)
    corr = eng.compute_correspondence(src, tgt, "head")
    assert corr.report.valid_count == 0
    assert corr.projections[0].invalid_reason == "roundtrip_mismatch"


@pytest.mark.skipif(
    not (SL_HEAD_LLM.is_file() and SL_UPPER_LLM.is_file() and REAL_BASE_OBJ.is_file() and FEMALE_TARGET.is_file()),
    reason="Official SL .llm or MakeHuman female assets not present",
)
def test_real_makehuman_pose_normalization_and_head_upper_correspondence() -> None:
    b = import_makehuman_obj(REAL_BASE_OBJ, target_paths=[FEMALE_TARGET], body_group_only=True)
    _, tf = normalize_avatar_orientation(b.mesh, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP)
    assert validate_coordinate_transform(b.mesh, tf) < 1e-4

    split_yup = split_head_and_body(b.mesh)
    mh_head = apply_transform_to_mesh(split_yup.head_mesh, tf)
    mh_body = apply_transform_to_mesh(split_yup.body_mesh, tf)
    orig_head_pos = mh_head.positions.copy()

    sl_head = load_llm(SL_HEAD_LLM)
    sl_upper = load_llm(SL_UPPER_LLM)

    pose_h = normalize_pose_to_sl(mh_head, sl_head, "head")
    assert pose_h.landmark_error_after_m < pose_h.landmark_error_before_m
    assert np.array_equal(mh_head.positions, orig_head_pos)  # Non-destructive

    pose_u = normalize_pose_to_sl(mh_body, sl_upper, "upper")
    assert pose_u.landmark_error_after_m < pose_u.landmark_error_before_m
    assert abs(pose_u.arm_rotation_deg[0]) > 15.0  # A-pose -> T-pose arm elevation detected

    eng_h = SurfaceCorrespondenceEngine(max_distance_m=0.04, max_normal_angle_deg=65.0, max_roundtrip_m=0.04)
    corr_h = eng_h.compute_correspondence(pose_h.normalized_mesh, sl_head, "head")
    assert corr_h.report.valid_coverage_ratio > 0.75
    assert corr_h.report.invalid_count > 0  # Inner mouth/lash regions properly marked invalid
    validate_correspondence(corr_h, max_mean_error_m=0.02, max_invalid_ratio=0.30)
