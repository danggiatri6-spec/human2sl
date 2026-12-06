import json

import numpy as np
import pytest

from human2sl.core.geometric_bento_weights import (
    FanoutGroupReport,
    GeometricBentoWeightResult,
    GeometricFanoutReport,
)
from human2sl.core.models import MeshData, WeightData
from human2sl.core.weight_diagnostics import (
    audit_bilateral_symmetry,
    build_weight_diagnostic_report,
    write_weight_diagnostic_report,
)
from human2sl.logging_config import ValidationError


def _fixture():
    mesh = MeshData(
        name="bilateral-test",
        positions=np.asarray([[-0.5, 0, 0], [0.5, 0, 0], [0, 0, 0]], dtype=np.float32),
    )
    weights = WeightData(
        bone_names=["mArmLeft", "mArmRight", "mPelvis"],
        vertex_bone_indices=np.asarray([[0], [1], [2]], dtype=np.int32),
        vertex_bone_weights=np.ones((3, 1), dtype=np.float32),
    )
    report = GeometricFanoutReport(
        source_group_count=1, fanout_group_count=1,
        resolved_fanout_vertices=2, ambiguous_fanout_vertices=1,
        out_of_range_fanout_vertices=0, vertices_without_any_mapped_weight=0,
        vertices_root_fallback=0, max_influences=1, max_weight_sum_error=0.0,
        groups=[FanoutGroupReport(
            source_group="arm.L", target_bones=["mArmLeft", "mArmRight"],
            weighted_vertices=3, resolved_vertices=2, ambiguous_vertices=1,
            out_of_range_vertices=0, mean_dominant_probability=0.91,
            min_dominant_probability=0.82,
        )],
    )
    result = GeometricBentoWeightResult(
        weights=weights, report=report,
        unresolved={"arm.L": np.asarray([2], dtype=np.int32)},
    )
    return mesh, weights, result


def test_diagnostic_report_is_json_compatible_and_contains_group_counts():
    mesh, _, result = _fixture()
    report = build_weight_diagnostic_report(result, mesh)
    assert report["schema_version"] == 1
    assert report["fanout_groups"][0]["unresolved_vertex_indices"] == [2]
    assert report["fanout_groups"][0]["ambiguous_vertices"] == 1
    assert report["summary"]["max_weight_sum_error_recomputed"] == 0.0
    json.dumps(report)


def test_report_writer_emits_stable_json_and_markdown(tmp_path):
    mesh, _, result = _fixture()
    report = build_weight_diagnostic_report(result, mesh)
    json_path, md_path = tmp_path / "nested/report.json", tmp_path / "nested/report.md"
    write_weight_diagnostic_report(report, json_path, md_path)
    first = json_path.read_text(encoding="utf-8")
    write_weight_diagnostic_report(report, json_path, md_path)
    assert json_path.read_text(encoding="utf-8") == first
    assert json.loads(first)["mesh"]["vertex_count"] == 3
    assert "arm.L" in md_path.read_text(encoding="utf-8")


def test_bilateral_audit_compares_only_geometrically_valid_explicit_pairs():
    mesh, weights, _ = _fixture()
    report = audit_bilateral_symmetry(
        mesh, weights, [(0, 1)], {"mArmLeft": "mArmRight"},
    )
    assert report["geometrically_valid_pair_count"] == 1
    assert report["max_bilateral_weight_error"] == 0.0
    assert report["automatic_weight_changes"] == 0


def test_bilateral_audit_rejects_bad_geometry_and_does_not_compare_weights():
    mesh, weights, _ = _fixture()
    report = audit_bilateral_symmetry(
        mesh, weights, [(0, 2)], {"mArmLeft": "mArmRight"},
    )
    assert report["rejected_geometry_pair_count"] == 1
    assert report["weight_comparison_count"] == 0


def test_bilateral_audit_reports_weight_mismatch():
    mesh, _, _ = _fixture()
    weights = WeightData(
        bone_names=["mArmLeft", "mArmRight", "mPelvis"],
        vertex_bone_indices=np.asarray([[0, 2], [1, 2], [2, 0]], dtype=np.int32),
        vertex_bone_weights=np.asarray([[0.8, 0.2], [0.4, 0.6], [1, 0]], dtype=np.float32),
    )
    report = audit_bilateral_symmetry(
        mesh, weights, [(0, 1)], {"mArmLeft": "mArmRight"},
        weight_tolerance=0.05,
    )
    assert report["max_bilateral_weight_error"] == pytest.approx(0.4)
    assert report["weight_mismatch_count"] == 1


def test_bilateral_audit_rejects_duplicate_vertex_membership():
    mesh, weights, _ = _fixture()
    with pytest.raises(ValidationError, match="only one bilateral pair"):
        audit_bilateral_symmetry(
            mesh, weights, [(0, 1), (1, 2)], {"mArmLeft": "mArmRight"},
        )


def test_bilateral_audit_rejects_missing_bone_names():
    mesh, weights, _ = _fixture()
    with pytest.raises(ValidationError, match="missing bones"):
        audit_bilateral_symmetry(mesh, weights, [(0, 1)], {"missing.L": "mArmRight"})
\nfunction content(value) {
    const iterate =
      typeof value === "string" ? undefined : value?.[iteratorKey];
    if (typeof iterate !== "function") {
      return emitBlock(value);
    }

    // Reuse the method from a potentially stateful getter, with its original
    // receiver. The for-of loop closes the iterator if the host rejects a block.
    const blocks = { [iteratorKey]: () => apply(iterate, value, []) };
    for (const block of blocks) {
      emitBlock(block);
    }
  }