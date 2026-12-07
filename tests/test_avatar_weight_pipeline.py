from types import SimpleNamespace
import os

import numpy as np
import pytest

from human2sl.core.avatar_weight_pipeline import (
    remap_makehuman_weights_by_provenance,
    transfer_region_weights_from_makehuman,
)
from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.models import MeshData
from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton
from human2sl.core.weight_transfer import MakeHumanWeights
from human2sl.logging_config import ValidationError


def _mesh(source_ids=(10, 11, 12)):
    return MeshData(
        name="region",
        positions=np.asarray([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        face_vertex_indices=np.asarray([[0, 1, 2]], dtype=np.int32),
        source_vertex_indices=np.asarray(source_ids, dtype=np.int32),
    )


def _weights():
    return MakeHumanWeights(
        groups={
            "arm.L": (
                np.asarray([10, 11, 12], dtype=np.int32),
                np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
            ),
            "unused.group": (
                np.asarray([13], dtype=np.int32),
                np.asarray([1.0], dtype=np.float32),
            ),
        },
        vertex_count=20,
        metadata={"version": 110},
    )


def _rig_and_mapping():
    bones = {
        "mPelvis": BentoBone(name="mPelvis", children=["mArmLeft", "mArmRight"]),
        "mArmLeft": BentoBone(
            name="mArmLeft", parent="mPelvis", bind_position=(-1.0, 0.0, 0.0),
            local_transform=np.asarray([[1,0,0,-1],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.float32),
            end=(0.0, 0.0, 0.0),
        ),
        "mArmRight": BentoBone(
            name="mArmRight", parent="mPelvis", bind_position=(1.0, 0.0, 0.0),
            local_transform=np.asarray([[1,0,0,1],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.float32),
            end=(0.0, 0.0, 0.0),
        ),
    }
    skeleton = BentoSkeleton(
        name="test", version="1", coordinate_system=CoordinateSystem.SL_Z_UP,
        bones=bones, root_bone="mPelvis",
    )
    mapping = SimpleNamespace(entries={
        "mArmLeft": SimpleNamespace(mapping_method="alias_match", mh_source_bones=("arm.L",)),
        "mArmRight": SimpleNamespace(mapping_method="alias_match", mh_source_bones=("arm.L",)),
    })
    return skeleton, mapping


def test_remap_weights_uses_original_source_vertex_ids_and_preserves_sparse_values():
    mesh = _mesh()
    remapped, report = remap_makehuman_weights_by_provenance(_weights(), mesh)

    indices, values = remapped.groups["arm.L"]
    np.testing.assert_array_equal(indices, [0, 1, 2])
    np.testing.assert_array_equal(values, [1.0, 1.0, 1.0])
    assert remapped.groups["unused.group"][0].size == 0
    assert remapped.vertex_count == 3
    assert remapped.metadata["version"] == 110
    assert report["source_vertex_count"] == 20
    assert report["source_weighted_mesh_vertices"] == 3
    assert report["mesh_vertices_without_source_weight"] == 0


def test_remap_rejects_missing_or_ambiguous_provenance():
    mesh = _mesh()
    mesh.source_vertex_indices = None
    with pytest.raises(ValidationError, match="no source_vertex_indices"):
        remap_makehuman_weights_by_provenance(_weights(), mesh)

    duplicate = _mesh((10, 10, 12))
    with pytest.raises(ValidationError, match="duplicate source vertex IDs"):
        remap_makehuman_weights_by_provenance(_weights(), duplicate)

    out_of_range = _mesh((10, 11, 99))
    with pytest.raises(ValidationError, match="outside the MHW vertex domain"):
        remap_makehuman_weights_by_provenance(_weights(), out_of_range)


def test_region_transfer_resolves_clear_fanout_and_reports_ambiguous_vertex():
    mesh = _mesh()
    skeleton, mapping = _rig_and_mapping()
    result = transfer_region_weights_from_makehuman(
        _weights(), mesh, mapping, skeleton, strict_fanout=False,
    )

    assert result.weights.vertex_bone_weights.shape[0] == 3
    assert result.weights.bone_names == ["mArmLeft", "mArmRight", "mPelvis"]
    assert np.all(np.count_nonzero(result.weights.vertex_bone_weights > 1e-8, axis=1) == 1)
    assert result.resolution.report.resolved_fanout_vertices == 2
    assert result.resolution.report.ambiguous_fanout_vertices == 0
    assert result.resolution.report.out_of_range_fanout_vertices == 1
    assert result.resolution.unresolved["arm.L"].tolist() == [2]
    assert result.source_vertex_count == 20
    assert result.mapped_mesh_vertices == 3
    assert result.mesh_vertices_without_source_weight == 0
    assert np.allclose(result.weights.vertex_bone_weights.sum(axis=1), 1.0)


def test_real_makehuman_weights_follow_final_head_upper_lower_uv_relayout(tmp_path):
    """Exercise the same provenance path used by the desktop's three-region export."""
    from pathlib import Path

    from human2sl.core.coordinate_engine import (
        CoordinateSystem,
        apply_transform_to_mesh,
        normalize_avatar_orientation,
    )
    from human2sl.core.export_engine import SLExportPackage, export_sl_collada, validate_collada_dae
    from human2sl.core.weight_diagnostics import build_weight_diagnostic_report, write_weight_diagnostic_report
    from human2sl.core.pose_normalization import normalize_full_body_to_sl, normalize_pose_to_sl
    from human2sl.core.skeleton_engine import (
        convert_skeleton_coordinate_system,
        load_makehuman_skeleton,
        load_sl_bento_skeleton,
    )
    from human2sl.core.skeleton_mapping import map_makehuman_to_sl_skeleton
    from human2sl.core.split_engine import split_head_and_body
    from human2sl.core.uv_relayout import relayout_uvs_to_sl
    from human2sl.core.weight_transfer import load_makehuman_weights
    from human2sl.io.llm_loader import load_llm
    from human2sl.core.mesh_engine import load_obj

    root = Path(__file__).resolve().parents[1]
    source_full = load_obj(root / "assets/reference/makehuman/base.obj")
    source_weights = load_makehuman_weights(
        root / "tests/fixtures/makehuman/default_weights.mhw",
        vertex_count=source_full.vertex_count,
    )
    source_rig = load_makehuman_skeleton(
        root / "tests/fixtures/makehuman/default.mhskel", source_full,
    )
    _, transform = normalize_avatar_orientation(
        source_full, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP,
    )
    source_rig_sl = convert_skeleton_coordinate_system(source_rig, transform)
    assert source_rig_sl.bones["foot.L"].world_position[1] > 0.0
    assert source_rig_sl.bones["foot.R"].world_position[1] < 0.0
    sl_ref = root / "assets/reference/sl_avatar"
    target_skeleton = load_sl_bento_skeleton(sl_ref / "avatar_skeleton.xml")
    mapping = map_makehuman_to_sl_skeleton(source_rig_sl, target_skeleton)
    assert {"upperleg02.L", "pelvis.L"}.issubset(set(mapping.entries["mHipLeft"].mh_source_bones))
    assert {"upperleg02.L", "lowerleg02.L"}.issubset(set(mapping.entries["mKneeLeft"].mh_source_bones))
    assert "lowerleg02.L" in mapping.entries["mAnkleLeft"].mh_source_bones
    assert {"toe2-1.L", "toe3-1.L", "toe4-1.L", "toe5-1.L"}.issubset(set(mapping.entries["mToeLeft"].mh_source_bones))

    split = split_head_and_body(source_full)
    head_source = apply_transform_to_mesh(split.head_mesh, transform)
    body_source = apply_transform_to_mesh(split.body_mesh, transform)
    head_target = load_llm(sl_ref / "head/avatar_head.llm")
    upper_target = load_llm(sl_ref / "upper/avatar_upper_body.llm")
    lower_target = load_llm(sl_ref / "lower/avatar_lower_body.llm")
    head_source = normalize_pose_to_sl(head_source, head_target, "head").normalized_mesh
    body_source = normalize_full_body_to_sl(
        body_source, upper_target, lower_target,
    )
    head_parts, _ = relayout_uvs_to_sl(head_source, {"head": head_target})
    body_parts, _ = relayout_uvs_to_sl(
        body_source, {"upper": upper_target, "lower": lower_target},
    )
    regions = {**head_parts, **body_parts}
    assert set(regions) == {"head", "upper", "lower"}
    evidence_root = Path(os.environ.get("HUMAN2SL_DIAGNOSTICS_DIR", str(tmp_path))) / "desktop-provenance"
    evidence_root.mkdir(parents=True, exist_ok=True)
    dae_root = evidence_root / "dae"
    dae_root.mkdir(parents=True, exist_ok=True)

    for region, mesh in regions.items():
        if region == "lower":
            remapped_source, _ = remap_makehuman_weights_by_provenance(source_weights, mesh)
            left_foot = remapped_source.groups["foot.L"][0]
            right_foot = remapped_source.groups["foot.R"][0]
            left_toe = remapped_source.groups["toe1-1.L"][0]
            right_toe = remapped_source.groups["toe1-1.R"][0]
            assert float(mesh.positions[left_foot, 1].mean()) > 0.0
            assert float(mesh.positions[right_foot, 1].mean()) < 0.0
            assert float(mesh.positions[left_toe, 1].mean()) > 0.0
            assert float(mesh.positions[right_toe, 1].mean()) < 0.0
        transferred = transfer_region_weights_from_makehuman(
            source_weights, mesh, mapping, target_skeleton, strict_fanout=False,
        )
        assert transferred.weights.vertex_bone_indices.shape[0] == mesh.vertex_count
        assert transferred.source_weighted_mesh_vertices > 0
        assert transferred.mesh_vertices_without_source_weight == 0
        assert transferred.unmapped_mesh_vertices == 0
        assert transferred.resolution.report.max_influences <= 4
        report = build_weight_diagnostic_report(transferred.resolution, mesh)
        remapped_groups, _ = remap_makehuman_weights_by_provenance(source_weights, mesh)
        report["source_group_geometry"] = {}
        geometry_groups = set(group_report.source_group for group_report in transferred.resolution.report.groups)
        geometry_groups.update(name for name in ("upperleg01.L", "upperleg02.L", "lowerleg01.L", "lowerleg02.L", "foot.L", "toe1-1.L", "upperleg01.R", "upperleg02.R", "lowerleg01.R", "lowerleg02.R", "foot.R", "toe1-1.R") if name in remapped_groups.groups)
        for group_name in sorted(geometry_groups):
            group_indices, group_values = remapped_groups.groups[group_name]
            group_positions = mesh.positions[group_indices]
            report["source_group_geometry"][group_name] = {
                "weighted_vertex_count": int(group_indices.size),
                "weight_quantiles": np.quantile(group_values, [0.0, 0.25, 0.5, 0.75, 0.95, 1.0]).tolist() if group_values.size else [],
                "position_min": group_positions.min(axis=0).tolist() if group_indices.size else [],
                "position_max": group_positions.max(axis=0).tolist() if group_indices.size else [],
                "position_z_quantiles": np.quantile(group_positions[:, 2], [0.0, 0.25, 0.5, 0.75, 0.95, 1.0]).tolist() if group_indices.size else [],
            }
        report["source_bone_positions"] = {
            name: list(mapping.mh_skeleton.bones[name].world_position)
            for name in ("upperleg01.L", "upperleg02.L", "lowerleg01.L", "lowerleg02.L", "foot.L", "toe1-1.L", "upperleg01.R", "upperleg02.R", "lowerleg01.R", "lowerleg02.R", "foot.R", "toe1-1.R")
            if name in mapping.mh_skeleton.bones
        }
        report["target_bone_positions"] = {
            name: list(mapping.sl_skeleton.bones[name].world_position)
            for name in ("mHipLeft", "mKneeLeft", "mAnkleLeft", "mFootLeft", "mToeLeft", "mHipRight", "mKneeRight", "mAnkleRight", "mFootRight", "mToeRight")
            if name in mapping.sl_skeleton.bones
        }
        report["source_provenance"] = {
            "source_vertex_count": transferred.source_vertex_count,
            "mapped_mesh_vertices": transferred.mapped_mesh_vertices,
            "unmapped_mesh_vertices": transferred.unmapped_mesh_vertices,
            "source_weighted_mesh_vertices": transferred.source_weighted_mesh_vertices,
            "mesh_vertices_without_source_weight": transferred.mesh_vertices_without_source_weight,
            "transfer_method": "exact_source_vertex_provenance_plus_bento_bind_space_fanout",
        }
        write_weight_diagnostic_report(
            report, evidence_root / f"{region}-weights.json",
            evidence_root / f"{region}-weights.md",
        )
        np.testing.assert_allclose(
            transferred.weights.vertex_bone_weights.sum(axis=1),
            np.ones(mesh.vertex_count), atol=1e-5,
        )
        dae = export_sl_collada(SLExportPackage(
            mesh=mesh,
            skeleton=target_skeleton,
            weights=transferred.weights,
            output_dir=dae_root,
            asset_name=f"provenance_{region}",
        ))
        validate_collada_dae(dae)
        assert dae.is_file()
