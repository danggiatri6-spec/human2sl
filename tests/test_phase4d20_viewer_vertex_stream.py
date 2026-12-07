"""Regression tests for the exact COLLADA vertex-weight semantics used by LLDAELoader."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from human2sl.core.collada_viewer_audit import (
    _validate_viewer_position_weight_aliasing,
    _validate_viewer_vertex_weight_layout,
)
from human2sl.logging_config import ValidationError


def test_viewer_requires_packed_joint_weight_pairs() -> None:
    inputs = [
        ET.Element("input", semantic="JOINT", offset="0"),
        ET.Element("input", semantic="WEIGHT", offset="1"),
    ]
    _validate_viewer_vertex_weight_layout(inputs)


@pytest.mark.parametrize(
    "inputs",
    [
        [
            ET.Element("input", semantic="WEIGHT", offset="0"),
            ET.Element("input", semantic="JOINT", offset="1"),
        ],
        [
            ET.Element("input", semantic="JOINT", offset="0"),
            ET.Element("input", semantic="WEIGHT", offset="2"),
        ],
        [
            ET.Element("input", semantic="JOINT", offset="0"),
            ET.Element("input", semantic="WEIGHT", offset="1"),
            ET.Element("input", semantic="EXTRA", offset="2"),
        ],
    ],
)
def test_viewer_rejects_non_packed_vertex_weight_layout(inputs: list[ET.Element]) -> None:
    with pytest.raises(ValidationError, match="packed \\[JOINT, WEIGHT\\] pairs"):
        _validate_viewer_vertex_weight_layout(inputs)


def test_coincident_positions_with_identical_weights_are_safe() -> None:
    positions = np.asarray(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    signatures = [
        ((3, 0.75), (4, 0.25)),
        ((3, 0.75), (4, 0.25)),
        ((5, 1.0),),
    ]
    _validate_viewer_position_weight_aliasing(positions, signatures)


def test_coincident_positions_with_different_weights_are_rejected() -> None:
    positions = np.asarray(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    signatures = [
        ((3, 0.75), (4, 0.25)),
        ((3, 0.5), (5, 0.5)),
    ]
    with pytest.raises(ValidationError, match="would overwrite"):
        _validate_viewer_position_weight_aliasing(positions, signatures)


def test_disconnected_components_get_independent_viewer_weight_maps(tmp_path) -> None:
    from pathlib import Path

    from human2sl.core.export_engine import SLExportPackage, export_sl_collada
    from human2sl.core.models import MeshData, WeightData
    from human2sl.core.skeleton_engine import load_sl_bento_skeleton

    root = Path(__file__).resolve().parents[1]
    skeleton = load_sl_bento_skeleton(root / "assets/reference/sl_avatar/avatar_skeleton.xml")
    mesh = MeshData(
        name="coincident_components",
        positions=np.asarray(
            [
                [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0],
                [0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.1, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        face_vertex_indices=np.asarray([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
    )
    weights = WeightData(
        bone_names=["mPelvis", "mHead"],
        vertex_bone_indices=np.asarray([[1], [1], [1], [0], [0], [0]], dtype=np.int32),
        vertex_bone_weights=np.ones((6, 1), dtype=np.float32),
    )
    dae = export_sl_collada(SLExportPackage(
        mesh=mesh,
        skeleton=skeleton,
        weights=weights,
        output_dir=tmp_path,
        asset_name="coincident_components",
    ))

    root_xml = ET.parse(dae).getroot()
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    controllers = root_xml.findall("c:library_controllers/c:controller", ns)
    geometries = root_xml.findall("c:library_geometries/c:geometry", ns)
    assert len(controllers) == 2
    assert len(geometries) == 2
    assert len(root_xml.findall(".//c:visual_scene/c:node[@type='JOINT']", ns)) == 1
    assert all(
        audit["joint_count"] >= 11
        for audit in __import__(
            "human2sl.core.collada_viewer_audit", fromlist=["audit_collada_skin_for_viewer"]
        ).audit_collada_skin_for_viewer(dae)["controllers"]
    )
