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
