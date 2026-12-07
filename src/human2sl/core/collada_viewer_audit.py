"""Second Life Viewer-oriented validation of exported COLLADA skin controllers.

This is an independent structural audit based on the public LLModelLoader /
LLFloaterModelPreview parsing contract. It does not emulate the Viewer GPU or
claim that a model has been uploaded in-world.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from human2sl.core.export_engine import COLLADA_NS
from human2sl.logging_config import ValidationError
from human2sl.specs.sl_spec import (
    SL_VIEWER_JOINT_POSITION_REQUIRED_JOINTS,
    SL_VIEWER_LEGACY_REQUIRED_JOINTS,
)


_NS = {"c": COLLADA_NS}


def _required(parent: ET.Element, path: str, label: str) -> ET.Element:
    node = parent.find(path, _NS)
    if node is None:
        raise ValidationError(f"COLLADA Viewer audit: missing {label}.")
    return node


def _tokens(node: ET.Element, label: str) -> list[str]:
    return (node.text or "").split()


def _validate_viewer_vertex_weight_layout(inputs: list[ET.Element]) -> None:
    """Enforce the packed pair layout hard-coded by LLDAELoader's v-stream reader."""
    layout = {
        (item.attrib.get("semantic", ""), int(item.attrib.get("offset", "-1")))
        for item in inputs
    }
    if len(inputs) != 2 or layout != {("JOINT", 0), ("WEIGHT", 1)}:
        raise ValidationError(
            "COLLADA Viewer audit: LLDAELoader reads each v-stream influence as "
            "packed [JOINT, WEIGHT] pairs; exactly JOINT offset=0 and WEIGHT "
            "offset=1 are supported."
        )


def _read_geometry_positions(geometry: ET.Element, expected_count: int) -> np.ndarray:
    """Read the POSITION stream that LLDAELoader turns into position-keyed weights."""
    vertices = _required(geometry, "c:mesh/c:vertices", "geometry vertices")
    position_inputs = [
        item for item in vertices.findall("c:input", _NS)
        if item.attrib.get("semantic") == "POSITION"
    ]
    if len(position_inputs) != 1:
        raise ValidationError("COLLADA Viewer audit: geometry must expose exactly one POSITION input.")
    source_id = position_inputs[0].attrib.get("source", "").lstrip("#")
    source = next(
        (item for item in geometry.findall("c:mesh/c:source", _NS)
         if item.attrib.get("id") == source_id),
        None,
    )
    if source is None:
        raise ValidationError("COLLADA Viewer audit: geometry POSITION source is unresolved.")
    array = _required(source, "c:float_array", "geometry POSITION float_array")
    accessor = _required(source, "c:technique_common/c:accessor", "geometry POSITION accessor")
    count = int(accessor.attrib.get("count", "-1"))
    stride = int(accessor.attrib.get("stride", "1"))
    values = np.asarray([float(value) for value in _tokens(array, "POSITION array")], dtype=np.float64)
    if (count != expected_count or stride < 3 or values.size != count * stride
            or int(array.attrib.get("count", "-1")) != values.size
            or not np.all(np.isfinite(values))):
        raise ValidationError("COLLADA Viewer audit: POSITION array/accessor dimensions or values are invalid.")
    return values.reshape((count, stride))[:, :3].astype(np.float32)


def _validate_viewer_position_weight_aliasing(
    positions: np.ndarray,
    signatures: list[tuple[tuple[int, float], ...]],
) -> None:
    """Reject coincident positions whose distinct weights would overwrite in LLModel's map."""
    points = np.asarray(positions, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) != len(signatures):
        raise ValidationError("COLLADA Viewer audit: position/weight signature counts do not agree.")
    first_for_position: dict[tuple[float, float, float], int] = {}
    for index, point in enumerate(points):
        key = tuple(float(value) for value in point)
        previous = first_for_position.get(key)
        if previous is not None and signatures[previous] != signatures[index]:
            raise ValidationError(
                "COLLADA Viewer audit: coincident POSITION vertices "
                f"{previous} and {index} have different skin weights; "
                "LLDAELoader stores weights by position and one entry would overwrite the other."
            )
        first_for_position.setdefault(key, index)


def _viewer_matrix(values: list[float]) -> np.ndarray:
    """Reconstruct LLMatrix4 using LLModelLoader's indexed float-array read."""
    if len(values) != 16 or not np.all(np.isfinite(values)):
        raise ValidationError("COLLADA Viewer audit: matrix must contain 16 finite values.")
    matrix = np.empty((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            matrix[i, j] = values[i + j * 4]
    return matrix


def audit_collada_skin_for_viewer(dae_path: str | Path) -> dict[str, Any]:
    """Validate skin source links, Viewer matrix decoding, and vertex index streams."""
    path = Path(dae_path)
    if not path.is_file():
        raise ValidationError(f"COLLADA Viewer audit: file not found: {path}")
    root = ET.parse(path).getroot()
    asset = _required(root, "c:asset", "asset metadata")
    unit = _required(asset, "c:unit", "asset unit")
    if unit.attrib.get("name") != "meter" or not np.isclose(
        float(unit.attrib.get("meter", "nan")), 1.0, atol=1e-9
    ):
        raise ValidationError("COLLADA Viewer audit: exported SL asset must declare meter=1.")
    up_axis = _required(asset, "c:up_axis", "asset up_axis")
    if (up_axis.text or "").strip() != "Z_UP":
        raise ValidationError("COLLADA Viewer audit: exported SL asset must declare Z_UP.")
    controllers = root.findall(".//c:library_controllers/c:controller", _NS)
    if not controllers:
        return {"skinned": False, "controller_count": 0}

    visual_scene = _required(root, "c:library_visual_scenes/c:visual_scene", "visual_scene")
    node_by_id = {
        node.attrib["id"]: node
        for node in visual_scene.findall(".//c:node", _NS)
        if node.attrib.get("id")
    }
    reports: list[dict[str, Any]] = []

    for controller in controllers:
        skin = _required(controller, "c:skin", "controller skin")
        bind_shape = _required(skin, "c:bind_shape_matrix", "bind_shape_matrix")
        bind_shape_values = [float(x) for x in _tokens(bind_shape, "bind_shape_matrix")]
        bind_shape_matrix = _viewer_matrix(bind_shape_values)
        if not np.allclose(bind_shape_matrix, np.eye(4), atol=1e-7):
            raise ValidationError("COLLADA Viewer audit: SL export requires an identity bind_shape_matrix.")
        geometry_ref = skin.attrib.get("source", "").lstrip("#")
        if not geometry_ref:
            raise ValidationError("COLLADA Viewer audit: skin has no geometry source.")
        geometry = next(
            (g for g in root.findall(".//c:library_geometries/c:geometry", _NS)
             if g.attrib.get("id") == geometry_ref),
            None,
        )
        if geometry is None:
            raise ValidationError(f"COLLADA Viewer audit: missing geometry '{geometry_ref}'.")
        position_accessor = _required(
            geometry, ".//c:source/c:technique_common/c:accessor", "position accessor"
        )
        vertex_count = int(position_accessor.attrib["count"])
        geometry_positions = _read_geometry_positions(geometry, vertex_count)

        source_by_id = {
            source.attrib["id"]: source
            for source in skin.findall("c:source", _NS)
            if source.attrib.get("id")
        }
        joints = _required(skin, "c:joints", "joints element")
        joint_inputs = {
            item.attrib.get("semantic"): item.attrib.get("source", "").lstrip("#")
            for item in joints.findall("c:input", _NS)
        }
        joint_source = source_by_id.get(joint_inputs.get("JOINT", ""))
        ibm_source = source_by_id.get(joint_inputs.get("INV_BIND_MATRIX", ""))
        if joint_source is None or ibm_source is None:
            raise ValidationError("COLLADA Viewer audit: JOINT or INV_BIND_MATRIX source is unresolved.")

        name_array = _required(joint_source, "c:Name_array", "JOINT Name_array")
        joint_names = _tokens(name_array, "JOINT Name_array")
        declared_joint_count = int(name_array.attrib.get("count", "-1"))
        joint_accessor = _required(joint_source, "c:technique_common/c:accessor", "JOINT accessor")
        if declared_joint_count != len(joint_names) or int(joint_accessor.attrib["count"]) != len(joint_names):
            raise ValidationError("COLLADA Viewer audit: JOINT Name_array/accessor count mismatch.")
        if not joint_names or len(set(joint_names)) != len(joint_names):
            raise ValidationError("COLLADA Viewer audit: JOINT names must be non-empty and unique.")
        missing_legacy = [name for name in SL_VIEWER_LEGACY_REQUIRED_JOINTS if name not in joint_names]
        if missing_legacy:
            raise ValidationError(
                "COLLADA Viewer audit: legacy skin upload requires these Viewer joints: "
                + ", ".join(missing_legacy)
            )

        ibm_array = _required(ibm_source, "c:float_array", "inverse bind float_array")
        ibm_values = np.asarray([float(x) for x in _tokens(ibm_array, "inverse bind array")], dtype=np.float64)
        ibm_count = int(ibm_array.attrib.get("count", "-1"))
        ibm_accessor = _required(ibm_source, "c:technique_common/c:accessor", "inverse bind accessor")
        if ibm_count != ibm_values.size or ibm_values.size != len(joint_names) * 16:
            raise ValidationError("COLLADA Viewer audit: inverse bind array count does not match JOINT count.")
        if int(ibm_accessor.attrib["count"]) != len(joint_names) or int(ibm_accessor.attrib.get("stride", "1")) != 16:
            raise ValidationError("COLLADA Viewer audit: inverse bind accessor count/stride mismatch.")
        ibm_matrices = [
            _viewer_matrix(ibm_values[i * 16:(i + 1) * 16].tolist())
            for i in range(len(joint_names))
        ]

        instance = next(
            (item for item in visual_scene.findall(".//c:instance_controller", _NS)
             if item.attrib.get("url", "").lstrip("#") == controller.attrib.get("id")),
            None,
        )
        if instance is None:
            raise ValidationError("COLLADA Viewer audit: controller is not instantiated in visual_scene.")
        skeleton_refs = [(_node.text or "").strip().lstrip("#")
                         for _node in instance.findall("c:skeleton", _NS)]
        if not skeleton_refs or any(ref not in node_by_id for ref in skeleton_refs):
            raise ValidationError("COLLADA Viewer audit: instance_controller skeleton root is missing.")

        joint_node_by_sid: dict[str, ET.Element] = {}
        scene_joint_nodes: dict[str, ET.Element] = {}
        for skeleton_ref in skeleton_refs:
            root_node = node_by_id[skeleton_ref]
            for node in [root_node, *root_node.findall(".//c:node", _NS)]:
                if node.attrib.get("type") != "JOINT":
                    continue
                name = node.attrib.get("name", "")
                sid = node.attrib.get("sid", "")
                if not name or not sid or name != sid:
                    raise ValidationError("COLLADA Viewer audit: every scene JOINT needs matching non-empty name and sid.")
                if name in scene_joint_nodes and scene_joint_nodes[name] is not node:
                    raise ValidationError(f"COLLADA Viewer audit: duplicate scene joint name '{name}'.")
                if sid in joint_node_by_sid and joint_node_by_sid[sid] is not node:
                    raise ValidationError(f"COLLADA Viewer audit: duplicate JOINT sid '{sid}' under skeleton roots.")
                matrix_node = node.find("c:matrix", _NS)
                if matrix_node is None or matrix_node.attrib.get("sid") != "transform":
                    raise ValidationError(
                        f"COLLADA Viewer audit: scene joint '{name}' needs a matrix with sid='transform' "
                        "for the Viewer joint-translation resolver."
                    )
                scene_joint_nodes[name] = node
                joint_node_by_sid[sid] = node
        if not scene_joint_nodes:
            raise ValidationError("COLLADA Viewer audit: declared skeleton roots contain no JOINT nodes.")
        missing_nodes = [name for name in joint_names if name not in joint_node_by_sid]
        if missing_nodes:
            raise ValidationError(
                "COLLADA Viewer audit: JOINT names do not resolve to skeleton node sid: "
                + ", ".join(missing_nodes[:10])
            )
        missing_scene_names = [name for name in joint_names if name not in scene_joint_nodes]
        if missing_scene_names:
            raise ValidationError(
                "COLLADA Viewer audit: skin JOINT names have no scene-parity node: "
                + ", ".join(missing_scene_names[:10])
            )

        global_cache: dict[int, np.ndarray] = {}
        def world_matrix(node: ET.Element) -> np.ndarray:
            key = id(node)
            if key in global_cache:
                return global_cache[key]
            matrix_el = node.find("c:matrix", _NS)
            local = np.eye(4, dtype=np.float64)
            if matrix_el is not None:
                raw = [float(x) for x in _tokens(matrix_el, "joint node matrix")]
                local = _viewer_matrix(raw)
            parent = next(
                (candidate for candidate in visual_scene.iter("{" + COLLADA_NS + "}node")
                 if node in list(candidate.findall("c:node", _NS))),
                None,
            )
            result = world_matrix(parent) @ local if parent is not None else local
            global_cache[key] = result
            return result

        bind_errors = []
        for index, name in enumerate(joint_names):
            identity_error = float(np.max(np.abs(ibm_matrices[index] @ world_matrix(joint_node_by_sid[name]) - np.eye(4))))
            bind_errors.append(identity_error)
        max_bind_error = max(bind_errors, default=0.0)
        if max_bind_error > 2e-4:
            raise ValidationError(
                f"COLLADA Viewer audit: inverse-bind × decoded joint-world matrix is not identity "
                f"(max error {max_bind_error:.6g})."
            )

        vertex_weights = _required(skin, "c:vertex_weights", "vertex_weights")
        if int(vertex_weights.attrib.get("count", "-1")) != vertex_count:
            raise ValidationError("COLLADA Viewer audit: vertex_weights count differs from geometry position count.")
        inputs = vertex_weights.findall("c:input", _NS)
        offsets: dict[str, int] = {}
        sources: dict[str, ET.Element] = {}
        for item in inputs:
            semantic = item.attrib.get("semantic", "")
            if semantic in offsets:
                raise ValidationError(f"COLLADA Viewer audit: duplicate vertex_weights input '{semantic}'.")
            offsets[semantic] = int(item.attrib.get("offset", "-1"))
            sources[semantic] = source_by_id.get(item.attrib.get("source", "").lstrip("#"))
        if ("JOINT" not in offsets or "WEIGHT" not in offsets
                or sources.get("JOINT") is not joint_source or sources["WEIGHT"] is None):
            raise ValidationError("COLLADA Viewer audit: vertex_weights needs the skin JOINT source and a valid WEIGHT source.")
        if any(offset < 0 for offset in offsets.values()) or len(set(offsets.values())) != len(offsets):
            raise ValidationError("COLLADA Viewer audit: input offsets must be nonnegative and unique.")
        _validate_viewer_vertex_weight_layout(inputs)
        stride = 2
        vcount_node = _required(vertex_weights, "c:vcount", "vertex_weights vcount")
        v_node = _required(vertex_weights, "c:v", "vertex_weights v")
        vcounts = [int(x) for x in _tokens(vcount_node, "vcount")]
        packed = [int(x) for x in _tokens(v_node, "v")]
        if len(vcounts) != vertex_count or any(value < 1 or value > 4 for value in vcounts):
            raise ValidationError("COLLADA Viewer audit: vcount must contain 1–4 influences per geometry vertex.")
        if sum(vcounts) * stride != len(packed):
            raise ValidationError("COLLADA Viewer audit: vcount and interleaved v stream length disagree.")

        weight_array = _required(sources["WEIGHT"], "c:float_array", "weight float_array")
        weight_values = np.asarray([float(x) for x in _tokens(weight_array, "weight array")], dtype=np.float64)
        weight_accessor = _required(sources["WEIGHT"], "c:technique_common/c:accessor", "weight accessor")
        if (int(weight_array.attrib.get("count", "-1")) != weight_values.size
                or int(weight_accessor.attrib.get("count", "-1")) != weight_values.size
                or not np.all(np.isfinite(weight_values))):
            raise ValidationError("COLLADA Viewer audit: weight float_array/accessor count or values are invalid.")
        joint_offset, weight_offset = offsets["JOINT"], offsets["WEIGHT"]
        cursor = 0
        max_influences = 0
        max_weight_sum_error = 0.0
        vertex_weight_signatures: list[tuple[tuple[int, float], ...]] = []
        for vertex_index, influence_count in enumerate(vcounts):
            positive_total = 0.0
            positive_count = 0
            positive_pairs: list[tuple[int, float]] = []
            for _ in range(influence_count):
                pair = packed[cursor:cursor + stride]
                cursor += stride
                joint_index, weight_index = pair[joint_offset], pair[weight_offset]
                if joint_index < -1 or joint_index >= len(joint_names):
                    raise ValidationError(f"COLLADA Viewer audit: vertex {vertex_index} has invalid JOINT index {joint_index}.")
                if weight_index < 0 or weight_index >= len(weight_values):
                    raise ValidationError(f"COLLADA Viewer audit: vertex {vertex_index} has invalid WEIGHT index {weight_index}.")
                value = float(weight_values[weight_index])
                if value < 0.0:
                    raise ValidationError(f"COLLADA Viewer audit: vertex {vertex_index} has a negative weight.")
                if joint_index == -1 and value > 0.0:
                    raise ValidationError(
                        f"COLLADA Viewer audit: vertex {vertex_index} assigns positive weight to a null JOINT slot."
                    )
                if joint_index != -1 and value > 0.0:
                    positive_total += value
                    positive_count += 1
                    positive_pairs.append((joint_index, value))
            if positive_count == 0 or abs(positive_total - 1.0) > 1e-4:
                raise ValidationError(
                    f"COLLADA Viewer audit: vertex {vertex_index} has non-normalized positive influences "
                    f"(sum={positive_total:.7g})."
                )
            max_influences = max(max_influences, positive_count)
            max_weight_sum_error = max(max_weight_sum_error, abs(positive_total - 1.0))
            normalized_pairs = [
                (joint, round(float(np.float32(np.float32(weight) * np.float32(1.0 / positive_total))), 6))
                for joint, weight in sorted(positive_pairs, key=lambda pair: -pair[1])
            ]
            vertex_weight_signatures.append(tuple(normalized_pairs))

        _validate_viewer_position_weight_aliasing(geometry_positions, vertex_weight_signatures)

        reports.append({
            "controller": controller.attrib.get("id", ""),
            "geometry": geometry_ref,
            "vertex_count": vertex_count,
            "joint_count": len(joint_names),
            "legacy_rig_ready": True,
            "legacy_required_joint_count": len(SL_VIEWER_LEGACY_REQUIRED_JOINTS),
            "scene_joint_count": len(scene_joint_nodes),
            "scene_joint_mapping_complete": True,
            "joint_position_scene_gate_passed": all(
                name in scene_joint_nodes for name in SL_VIEWER_JOINT_POSITION_REQUIRED_JOINTS
            ),
            "missing_joint_position_scene_names": [
                name for name in SL_VIEWER_JOINT_POSITION_REQUIRED_JOINTS
                if name not in scene_joint_nodes
            ],
            "max_positive_influences": max_influences,
            "max_bind_identity_error": max_bind_error,
            "max_weight_sum_error": max_weight_sum_error,
            "skeleton_roots": skeleton_refs,
            "viewer_matrix_decode": "LLModelLoader float-array index order",
        })

    return {
        "skinned": True,
        "controller_count": len(reports),
        "controllers": reports,
        "viewer_import_verified": False,
    }
