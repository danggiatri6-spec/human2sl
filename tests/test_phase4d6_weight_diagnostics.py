import json
import os
import xml.etree.ElementTree as ET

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
from human2sl.core.weight_transfer import MakeHumanWeights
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
    assert "nearest_distance_median_m" in report["fanout_groups"][0]
    assert "nearest_target_bone_counts" in report["fanout_groups"][0]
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


@pytest.mark.parametrize(
    ("region", "target_path"),
    [
        ("head", "assets/reference/sl_avatar/head/avatar_head.llm"),
        ("upper", "assets/reference/sl_avatar/upper/avatar_upper_body.llm"),
        ("lower", "assets/reference/sl_avatar/lower/avatar_lower_body.llm"),
    ],
)
def test_real_makehuman_head_upper_lower_weight_diagnostics(region, target_path, tmp_path):
    """Exercise diagnostics against all three pinned official SL regions."""
    from pathlib import Path

    from human2sl.core.coordinate_engine import (
        CoordinateSystem,
        apply_transform_to_mesh,
        normalize_avatar_orientation,
    )
    from human2sl.core.geometric_bento_weights import transfer_projected_weights_to_bento_geometrically
    from human2sl.core.geometric_weight_transfer import transfer_weights_across_topology
    from human2sl.core.mesh_engine import load_obj
    from human2sl.core.pose_normalization import normalize_pose_to_sl
    from human2sl.core.skeleton_engine import (
        convert_skeleton_coordinate_system,
        load_makehuman_skeleton,
        load_sl_bento_skeleton,
    )
    from human2sl.core.skeleton_mapping import map_makehuman_to_sl_skeleton
    from human2sl.core.split_engine import split_body_upper_lower, split_head_and_body
    from human2sl.core.weight_diagnostics import build_weight_diagnostic_report, write_weight_diagnostic_report
    from human2sl.core.weight_transfer import load_makehuman_weights
    from human2sl.io.llm_loader import load_llm

    root = Path(__file__).resolve().parents[1]
    source_full = load_obj(root / "assets/reference/makehuman/base.obj")
    source_rig = load_makehuman_skeleton(root / "tests/fixtures/makehuman/default.mhskel", source_full)
    split = split_head_and_body(source_full)
    _, transform = normalize_avatar_orientation(
        source_full, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP
    )
    source_rig_sl = convert_skeleton_coordinate_system(source_rig, transform)
    target_skeleton = load_sl_bento_skeleton(root / "assets/reference/sl_avatar/avatar_skeleton.xml")
    mapping = map_makehuman_to_sl_skeleton(source_rig_sl, target_skeleton)

    if region == "head":
        source_region = apply_transform_to_mesh(split.head_mesh, transform)
    else:
        body_sl = apply_transform_to_mesh(split.body_mesh, transform)
        upper, lower = split_body_upper_lower(body_sl, waist_ratio=0.62)
        source_region = upper if region == "upper" else lower

    target_region = load_llm(root / target_path)
    pose = normalize_pose_to_sl(source_region, target_region, region)
    full_weights = load_makehuman_weights(
        root / "tests/fixtures/makehuman/default_weights.mhw",
        vertex_count=source_full.vertex_count,
    )
    assert source_region.source_vertex_indices is not None
    original_to_local = np.full(source_full.vertex_count, -1, dtype=np.int32)
    original_to_local[source_region.source_vertex_indices] = np.arange(
        source_region.vertex_count, dtype=np.int32
    )
    local_groups = {}
    for name, (indices, values) in full_weights.groups.items():
        local = original_to_local[indices]
        keep = local >= 0
        local_groups[name] = (local[keep], values[keep])
    local_weights = MakeHumanWeights(
        groups=local_groups,
        vertex_count=source_region.vertex_count,
        metadata=full_weights.metadata,
    )
    projected = transfer_weights_across_topology(
        pose.normalized_mesh, target_region, local_weights,
        max_distance_m=0.06, max_normal_angle_deg=65.0,
    )
    resolved = transfer_projected_weights_to_bento_geometrically(
        projected.weights, target_region, mapping, target_skeleton, strict=False,
    )
    # Exercise the exact same per-mesh joint compaction used by COLLADA export
    # against real Head/Upper/Lower transferred weights.
    from human2sl.core.weight_engine import compact_weight_palette
    from human2sl.specs.sl_spec import SL_VIEWER_LEGACY_REQUIRED_JOINTS

    compact_weights, joint_remap = compact_weight_palette(
        resolved.weights,
        required_bone_names=SL_VIEWER_LEGACY_REQUIRED_JOINTS,
    )
    assert 11 <= len(compact_weights.bone_names) <= 110
    assert len(joint_remap) <= len(compact_weights.bone_names)
    assert all(name in compact_weights.bone_names for name in SL_VIEWER_LEGACY_REQUIRED_JOINTS)
    np.testing.assert_array_equal(
        compact_weights.vertex_bone_weights,
        resolved.weights.vertex_bone_weights,
    )
    for row, slot in zip(*np.nonzero(resolved.weights.vertex_bone_weights > 0.0)):
        old_index = int(resolved.weights.vertex_bone_indices[row, slot])
        new_index = int(compact_weights.vertex_bone_indices[row, slot])
        assert compact_weights.bone_names[new_index] == resolved.weights.bone_names[old_index]

    report = build_weight_diagnostic_report(resolved, target_region)
    output_dir = Path(os.environ.get("HUMAN2SL_DIAGNOSTICS_DIR", str(tmp_path)))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Produce real COLLADA exports for the pinned official SL region meshes.
    # These are structural/export-pipeline checks, not Viewer upload acceptance.
    from human2sl.core.collada_viewer_audit import audit_collada_skin_for_viewer
    from human2sl.core.export_engine import (
        SLExportPackage, export_sl_collada, validate_collada_dae,
    )

    collada_dir = output_dir / "collada"
    dae_path = export_sl_collada(SLExportPackage(
        mesh=target_region,
        skeleton=target_skeleton,
        weights=compact_weights,
        output_dir=collada_dir,
        asset_name=f"{region}_phase4d10",
    ))
    validate_collada_dae(dae_path)
    viewer_audit = audit_collada_skin_for_viewer(dae_path)
    assert viewer_audit["skinned"] is True
    assert viewer_audit["controllers"][0]["max_bind_identity_error"] < 2e-4
    assert viewer_audit["controllers"][0]["max_weight_sum_error"] < 1e-4
    dae_root = ET.parse(dae_path).getroot()
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    controllers = dae_root.findall(".//c:library_controllers/c:controller", ns)
    assert controllers
    assert len(controllers) == viewer_audit["controller_count"]

    # Each disconnected component is a separate Viewer model/controller, so
    # its position-keyed skin-weight map cannot collide with another component.
    from human2sl.core.viewer_palette import build_viewer_joint_palette

    component_palettes = []
    component_joint_names = []
    for controller_node, controller_report in zip(controllers, viewer_audit["controllers"]):
        skin_node = controller_node.find("c:skin", ns)
        assert skin_node is not None
        joint_input = next(
            item for item in skin_node.find("c:joints", ns).findall("c:input", ns)
            if item.attrib.get("semantic") == "JOINT"
        )
        joint_source_id = joint_input.attrib["source"].lstrip("#")
        joint_source = next(
            item for item in skin_node.findall("c:source", ns)
            if item.attrib.get("id") == joint_source_id
        )
        component_array = joint_source.find("c:Name_array", ns)
        assert component_array is not None
        names = component_array.text.split()
        assert 11 <= len(names) <= 110
        assert controller_report["legacy_rig_ready"] is True
        palette = build_viewer_joint_palette(target_skeleton, names)
        assert len(palette.entries) == palette.world_matrices.shape[0]
        assert len(palette.entries) == palette.skin_offsets.shape[0]
        assert palette.entries[0].bone_name == "__viewer_avatar_root__"
        assert palette.entries[0].skin_joint_name is None
        component_joint_names.append(names)
        component_palettes.append(palette)

    # The first component keeps the stable legacy ID for downstream tools.
    joint_array = dae_root.find(
        f".//c:Name_array[@id='{region}_phase4d10_skin_joints_arr']", ns
    )
    assert joint_array is not None
    viewer_palette = component_palettes[0]
    all_component_palettes_consistent = all(
        len(palette.entries) == len(palette.skin_offsets)
        and palette.entries[0].bone_name == "__viewer_avatar_root__"
        for palette in component_palettes
    )

    export_manifest = {
        "region": region,
        "dae_file": dae_path.name,
        "vertex_count": target_region.vertex_count,
        "face_count": target_region.face_count,
        "controller_count": len(controllers),
        "component_count": len(controllers),
        "skin_joint_count": max(len(names) for names in component_joint_names),
        "skin_joint_count_total": sum(len(names) for names in component_joint_names),
        "skin_joint_names": sorted({name for names in component_joint_names for name in names}),
        "component_skin_joint_counts": [len(names) for names in component_joint_names],
        "scene_joint_count": viewer_audit["controllers"][0]["scene_joint_count"],
        "scene_joint_mapping_complete": viewer_audit["controllers"][0]["scene_joint_mapping_complete"],
        "legacy_rig_ready": viewer_audit["controllers"][0]["legacy_rig_ready"],
        "legacy_required_joint_count": viewer_audit["controllers"][0]["legacy_required_joint_count"],
        "joint_position_scene_gate_passed": viewer_audit["controllers"][0]["joint_position_scene_gate_passed"],
        "missing_joint_position_scene_names": viewer_audit["controllers"][0]["missing_joint_position_scene_names"],
        "max_bind_identity_error": viewer_audit["controllers"][0]["max_bind_identity_error"],
        "max_weight_sum_error": viewer_audit["controllers"][0]["max_weight_sum_error"],
        "max_influences": viewer_audit["controllers"][0]["max_positive_influences"],
        "viewer_render_entry_count": max(len(palette.entries) for palette in component_palettes),
        "viewer_pivot_slot_count": max(int(palette.skin_offsets.shape[0]) for palette in component_palettes),
        "viewer_avatar_root_entry": viewer_palette.entries[0].bone_name,
        "all_components_viewer_palette_consistent": all_component_palettes_consistent,
        "component_viewer_render_entry_counts": [len(palette.entries) for palette in component_palettes],
        "component_viewer_pivot_slot_counts": [int(palette.skin_offsets.shape[0]) for palette in component_palettes],
        "viewer_import_verified": viewer_audit["viewer_import_verified"],
    }
    manifest_path = collada_dir / f"{region}-export-manifest.json"
    manifest_path.write_text(
        json.dumps(export_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    assert export_manifest["scene_joint_count"] == len(target_skeleton.bones)
    assert export_manifest["scene_joint_mapping_complete"] is True
    assert export_manifest["legacy_rig_ready"] is True
    assert export_manifest["legacy_required_joint_count"] == 11
    assert export_manifest["joint_position_scene_gate_passed"] is True
    assert export_manifest["missing_joint_position_scene_names"] == []
    assert export_manifest["max_bind_identity_error"] < 2e-4
    assert export_manifest["max_weight_sum_error"] < 1e-4
    assert export_manifest["max_influences"] <= 4
    assert export_manifest["controller_count"] == export_manifest["component_count"]
    assert export_manifest["component_count"] >= 1
    assert export_manifest["all_components_viewer_palette_consistent"] is True
    assert len(export_manifest["component_skin_joint_counts"]) == export_manifest["component_count"]
    assert len(export_manifest["component_viewer_render_entry_counts"]) == export_manifest["component_count"]
    assert len(export_manifest["component_viewer_pivot_slot_counts"]) == export_manifest["component_count"]
    assert all(
        render_count == pivot_count
        for render_count, pivot_count in zip(
            export_manifest["component_viewer_render_entry_counts"],
            export_manifest["component_viewer_pivot_slot_counts"],
        )
    )
    assert export_manifest["viewer_import_verified"] is False

    json_path = output_dir / f"{region}-weights.json"
    markdown_path = output_dir / f"{region}-weights.md"
    write_weight_diagnostic_report(report, json_path, markdown_path)

    assert report["mesh"]["vertex_count"] == target_region.vertex_count
    assert report["summary"]["fanout_group_count"] >= 1
    assert report["summary"]["max_influences"] <= 4
    assert report["summary"]["max_weight_sum_error_recomputed"] < 1e-5
    assert report["summary"]["vertices_over_four_influences"] == 0
    assert report["fanout_groups"]
    assert json_path.is_file() and markdown_path.is_file()
    np.testing.assert_allclose(
        resolved.weights.vertex_bone_weights.sum(axis=1),
        np.ones(target_region.vertex_count),
        atol=1e-5,
    )



def test_real_region_export_acceptance_manifest_consistency():
    """Aggregate the three real-region manifests when running in CI."""
    from pathlib import Path

    output_dir_value = os.environ.get("HUMAN2SL_DIAGNOSTICS_DIR")
    if not output_dir_value:
        pytest.skip("Aggregate real-region acceptance report is generated in CI.")
    collada_dir = Path(output_dir_value) / "collada"
    regions = ("head", "upper", "lower")
    manifests = {
        region: json.loads((collada_dir / f"{region}-export-manifest.json").read_text(encoding="utf-8"))
        for region in regions
    }
    expected_custom_gate = {"head": True, "upper": True, "lower": True}
    scene_counts = {item["scene_joint_count"] for item in manifests.values()}
    assert len(scene_counts) == 1
    assert next(iter(scene_counts)) == 133

    for region, manifest in manifests.items():
        assert manifest["region"] == region
        assert manifest["scene_joint_mapping_complete"] is True
        assert manifest["legacy_rig_ready"] is True
        assert manifest["legacy_required_joint_count"] == 11
        assert manifest["joint_position_scene_gate_passed"] is expected_custom_gate[region]
        assert manifest["missing_joint_position_scene_names"] == []
        assert manifest["skin_joint_count"] <= 110
        assert manifest["skin_joint_count"] >= 11
        assert manifest["viewer_avatar_root_entry"] == "__viewer_avatar_root__"
        assert manifest["viewer_render_entry_count"] == manifest["viewer_pivot_slot_count"]
        assert manifest["all_components_viewer_palette_consistent"] is True
        assert manifest["component_count"] == manifest["controller_count"]
        assert len(manifest["component_viewer_render_entry_counts"]) == manifest["component_count"]
        assert all(
            render_count == pivot_count
            for render_count, pivot_count in zip(
                manifest["component_viewer_render_entry_counts"],
                manifest["component_viewer_pivot_slot_counts"],
            )
        )
        assert manifest["max_influences"] <= 4
        assert manifest["max_bind_identity_error"] < 2e-4
        assert manifest["max_weight_sum_error"] < 1e-4
        assert manifest["viewer_import_verified"] is False

    acceptance = {
        "schema_version": 1,
        "regions": manifests,
        "all_regions_scene_joint_count_consistent": True,
        "all_regions_legacy_skin_rig_ready": True,
        "all_regions_within_110_joint_limit": True,
        "all_regions_within_four_influence_limit": True,
        "all_regions_viewer_root_and_pivot_slots_consistent": True,
        "viewer_import_verified": False,
    }
    (collada_dir / "region-export-acceptance.json").write_text(
        json.dumps(acceptance, indent=2, sort_keys=True), encoding="utf-8"
    )
