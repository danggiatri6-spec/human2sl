import numpy as np

from human2sl.core.coordinate_engine import (
    CoordinateSystem,
    convert_coordinate_system,
)
from human2sl.core.models import MeshData


def test_makehuman_to_sl_is_proper_rotation_and_preserves_left_side():
    mesh = MeshData(
        name="axis-check",
        positions=np.asarray(
            [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float32,
        ),
        face_vertex_indices=np.asarray([[0, 1, 2]], dtype=np.int32),
    )
    converted, transform = convert_coordinate_system(
        mesh,
        CoordinateSystem.MAKEHUMAN_Y_UP,
        CoordinateSystem.SL_Z_UP,
    )

    # MakeHuman +X is avatar-left in its front-facing viewport; SL +Y is left.
    assert converted.positions[0, 1] > 0.0
    assert converted.positions[1, 1] < 0.0
    assert np.linalg.det(transform.rotation) == np.testing.assert_allclose(
        np.linalg.det(transform.rotation), 1.0, atol=1e-6
    )


def test_makehuman_to_sl_rotation_preserves_triangle_winding():
    mesh = MeshData(
        name="winding-check",
        positions=np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float32,
        ),
        face_vertex_indices=np.asarray([[0, 1, 2]], dtype=np.int32),
    )
    converted, transform = convert_coordinate_system(
        mesh,
        CoordinateSystem.MAKEHUMAN_Y_UP,
        CoordinateSystem.SL_Z_UP,
    )
    source_edges = mesh.positions[[1, 2]] - mesh.positions[0]
    target_edges = converted.positions[[1, 2]] - converted.positions[0]
    source_normal = np.cross(source_edges[0], source_edges[1])
    target_normal = np.cross(target_edges[0], target_edges[1])
    expected_normal = transform.apply_normals(source_normal[None, :])[0]
    expected_normal /= np.linalg.norm(expected_normal)

    np.testing.assert_allclose(
        target_normal / np.linalg.norm(target_normal),
        expected_normal,
        atol=1e-6,
    )
