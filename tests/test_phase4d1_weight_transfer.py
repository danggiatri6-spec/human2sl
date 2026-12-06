"""Phase 4D.1 tests for real MakeHuman weight parsing and Bento transfer."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from human2sl.core.weight_transfer import (
    load_makehuman_weights,
    transfer_makehuman_weights_to_bento,
)
from human2sl.logging_config import ValidationError


def _mapping(entries):
    bones = {name: object() for name in {"mPelvis", *entries.keys()}}
    return SimpleNamespace(
        entries={
            name: SimpleNamespace(
                mapping_method=method,
                mh_source_bones=tuple(sources),
            )
            for name, (sources, method) in entries.items()
        },
        sl_skeleton=SimpleNamespace(bones=bones),
    )


def test_load_makehuman_mhw_json_sparse_groups_and_metadata(tmp_path):
    path = tmp_path / "fixture.mhw"
    path.write_text(json.dumps({
        "name": "fixture",
        "version": 110,
        "license": "CC0",
        "weights": {
            "upperarm01.L": [[0, 0.75], [1, 0.25]],
            "lowerarm01.L": [[0, 0.25], [1, 0.75]],
            "empty.group": [],
        },
    }), encoding="utf-8")

    parsed = load_makehuman_weights(path, vertex_count=3)
    assert parsed.vertex_count == 3
    assert parsed.metadata["version"] == 110
    assert parsed.groups["empty.group"][0].size == 0
    assert parsed.groups["upperarm01.L"][0].tolist() == [0, 1]


@pytest.mark.parametrize("pairs", [
    [[-1, 0.5]],
    [[3, 0.5]],
    [[0, -0.1]],
    [[0, 1.1]],
    [[0, float("nan")]],
    [[0, 0.2], [0, 0.3]],
    [["0", 0.5]],
    [[0]],
])
def test_parser_rejects_invalid_weight_pairs(tmp_path, pairs):
    path = tmp_path / "bad.mhw"
    path.write_text(json.dumps({"weights": {"bone": pairs}}), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_makehuman_weights(path, vertex_count=3)


def test_transfer_uses_source_weights_and_normalizes_top_four(tmp_path):
    path = tmp_path / "source.mhw"
    path.write_text(json.dumps({
        "weights": {
            "upperarm01.L": [[0, 0.8], [1, 0.2]],
            "lowerarm01.L": [[0, 0.2], [1, 0.8]],
            "unmapped.extra": [[2, 1.0]],
        }
    }), encoding="utf-8")
    source = load_makehuman_weights(path, 3)
    mapping = _mapping({
        "mShoulderLeft": (("upperarm01.L",), "alias_match"),
        "mElbowLeft": (("lowerarm01.L",), "alias_match"),
    })

    result, report = transfer_makehuman_weights_to_bento(source, mapping)
    assert result.vertex_bone_indices.shape[0] == 3
    assert result.vertex_bone_indices.shape[1] <= 4
    assert np.allclose(result.vertex_bone_weights.sum(axis=1), 1.0)
    names = np.asarray(result.bone_names)
    for vertex in (0, 1):
        active = {
            names[i]
            for i, weight in zip(result.vertex_bone_indices[vertex],
                                 result.vertex_bone_weights[vertex])
            if weight > 0
        }
        assert active == {"mShoulderLeft", "mElbowLeft"}
    assert report.vertices_fallback_to_root == 1
    assert report.unmapped_source_groups == ["unmapped.extra"]


def test_transfer_rejects_ambiguous_source_reuse_without_override(tmp_path):
    path = tmp_path / "source.mhw"
    path.write_text(json.dumps({"weights": {"spine01": [[0, 1.0]]}}), encoding="utf-8")
    source = load_makehuman_weights(path, 1)
    mapping = _mapping({
        "mChest": (("spine01",), "anatomical_position"),
        "mSpine4": (("spine01",), "anatomical_position"),
    })
    with pytest.raises(ValidationError, match="Ambiguous"):
        transfer_makehuman_weights_to_bento(source, mapping)


def test_transfer_allows_explicit_resolution_of_reused_source(tmp_path):
    path = tmp_path / "source.mhw"
    path.write_text(json.dumps({"weights": {"spine01": [[0, 1.0]]}}), encoding="utf-8")
    source = load_makehuman_weights(path, 1)
    mapping = _mapping({
        "mChest": (("spine01",), "anatomical_position"),
        "mSpine4": (("spine01",), "anatomical_position"),
    })
    result, report = transfer_makehuman_weights_to_bento(
        source, mapping, source_to_target_overrides={"spine01": "mChest"}
    )
    assert result.bone_names[result.vertex_bone_indices[0, 0]] == "mChest"
    assert report.vertices_fallback_to_root == 0


def test_parser_rejects_non_numeric_weight(tmp_path):
    path = tmp_path / "bad.mhw"
    path.write_text(json.dumps({"weights": {"bone": [[0, "not-a-number"]]}}), encoding="utf-8")
    with pytest.raises(ValidationError, match="non-numeric"):
        load_makehuman_weights(path, vertex_count=1)


def test_transfer_rejects_override_to_unrelated_existing_bone(tmp_path):
    path = tmp_path / "source.mhw"
    path.write_text(json.dumps({"weights": {"spine01": [[0, 1.0]]}}), encoding="utf-8")
    source = load_makehuman_weights(path, 1)
    mapping = _mapping({
        "mChest": (("spine01",), "anatomical_position"),
        "mSpine4": (("spine01",), "anatomical_position"),
    })
    with pytest.raises(ValidationError, match="declared targets"):
        transfer_makehuman_weights_to_bento(
            source, mapping, source_to_target_overrides={"spine01": "mPelvis"}
        )


def test_parser_rejects_boolean_weight(tmp_path):
    path = tmp_path / "bad-bool.mhw"
    path.write_text(json.dumps({"weights": {"bone": [[0, True]]}}), encoding="utf-8")
    with pytest.raises(ValidationError, match="boolean"):
        load_makehuman_weights(path, vertex_count=1)
