"""SL Export Engine: autonomous Collada 1.4.1 (.dae) generator and SL compatibility validator."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from human2sl.core.models import MeshData, SkeletonData, TextureData, WeightData
from human2sl.core.asset_manifest import validate_collada_asset_references, write_export_manifest
from human2sl.core.skeleton_engine import BentoSkeleton, validate_skeleton_for_sl
from human2sl.core.texture_engine import save_texture, validate_texture_data
from human2sl.core.weight_engine import compact_weight_palette, validate_weights_for_sl
from human2sl.logging_config import ExportError
from human2sl.specs.sl_spec import SL_MAX_JOINTS_PER_MESH_OBJECT, SL_SUPPORTED_TEXTURE_SIZES, SL_VIEWER_LEGACY_REQUIRED_JOINTS

COLLADA_NS = "http://www.collada.org/2005/11/COLLADASchema"


@dataclass
class SLExportPackage:
    """Bundle of assets prepared for Second Life export."""

    mesh: MeshData
    diffuse_texture: Optional[TextureData] = None
    skeleton: Optional[SkeletonData | BentoSkeleton] = None
    weights: Optional[WeightData] = None
    output_dir: Path = Path("export")
    asset_name: str = "avatar_part"


@dataclass
class ExportValidationResult:
    """Result of pre-export Second Life compatibility checks."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def validate_sl_export_package(package: SLExportPackage) -> ExportValidationResult:
    """Validate mesh, texture, skeleton, and weights against SL export rules."""
    errors: List[str] = []
    warnings: List[str] = []

    try:
        package.mesh.validate()
    except Exception as exc:
        errors.append(f"Mesh validation failed: {exc}")

    if not package.mesh.has_uvs:
        warnings.append("Mesh has no UV coordinates; SL texture mapping will be missing.")

    if package.diffuse_texture is not None:
        texture_valid = True
        try:
            validate_texture_data(package.diffuse_texture)
        except Exception as exc:
            texture_valid = False
            errors.append(f"Texture validation failed: {exc}")
        if texture_valid:
            w, h = package.diffuse_texture.width, package.diffuse_texture.height
            if (w != h) or (w not in SL_SUPPORTED_TEXTURE_SIZES):
                warnings.append(
                    f"Texture size {w}x{h} is not a standard SL target size {SL_SUPPORTED_TEXTURE_SIZES}."
                )

    if package.skeleton is not None:
        skel_issues = validate_skeleton_for_sl(package.skeleton)
        warnings.extend(skel_issues)

    if package.weights is not None:
        try:
            validate_weights_for_sl(package.weights)
            if package.weights.vertex_bone_indices.shape[0] != package.mesh.vertex_count:
                errors.append(
                    "Weight vertex count does not match mesh vertex count "
                    f"({package.weights.vertex_bone_indices.shape[0]} != {package.mesh.vertex_count})."
                )
            if isinstance(package.skeleton, BentoSkeleton):
                missing_bones = sorted(set(package.weights.bone_names) - set(package.skeleton.bones))
                if missing_bones:
                    errors.append(
                        "Weights reference bones absent from the exported skeleton: "
                        + ", ".join(missing_bones[:12])
                    )
            elif package.skeleton is None:
                errors.append("Weights were provided without a skeleton.")
        except Exception as exc:
            errors.append(f"Weight validation failed: {exc}")

    return ExportValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)


def _fmt_floats(arr: np.ndarray) -> str:
    return " ".join(f"{float(x):.6f}" for x in arr.ravel())


def _fmt_ints(arr: np.ndarray) -> str:
    return " ".join(str(int(x)) for x in arr.ravel())

def _fmt_collada_matrix(matrix: np.ndarray) -> str:
    """Serialize a 4x4 matrix in COLLADA's column-major value order."""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ExportError(f"Expected 4x4 COLLADA matrix, got {mat.shape}.")
    return _fmt_floats(mat.T)


def _export_sl_collada_single_mesh(package: SLExportPackage) -> Path:
    """Export an SLExportPackage to a standalone Collada 1.4.1 (.dae) file (no Blender)."""
    val = validate_sl_export_package(package)
    if not val.is_valid:
        raise ExportError("; ".join(val.errors))

    out_dir = Path(package.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dae_path = out_dir / f"{package.asset_name}.dae"

    ET.register_namespace("", COLLADA_NS)
    root = ET.Element(f"{{{COLLADA_NS}}}COLLADA", version="1.4.1")

    asset = ET.SubElement(root, "asset")
    contrib = ET.SubElement(asset, "contributor")
    ET.SubElement(contrib, "authoring_tool").text = "human2sl"
    ET.SubElement(asset, "unit", name="meter", meter="1")
    ET.SubElement(asset, "up_axis").text = "Z_UP"

    # Optional texture & material
    mat_id = f"{package.asset_name}_mat"
    if package.diffuse_texture is not None:
        tex_name = f"{package.asset_name}_diffuse.png"
        save_texture(package.diffuse_texture, out_dir / tex_name)
        lib_img = ET.SubElement(root, "library_images")
        img_el = ET.SubElement(lib_img, "image", id=f"{package.asset_name}_img", name=tex_name)
        ET.SubElement(img_el, "init_from").text = tex_name

        lib_eff = ET.SubElement(root, "library_effects")
        eff = ET.SubElement(lib_eff, "effect", id=f"{mat_id}_eff")
        prof = ET.SubElement(eff, "profile_COMMON")
        newp1 = ET.SubElement(prof, "newparam", sid="tex_surface")
        surf = ET.SubElement(newp1, "surface", type="2D")
        ET.SubElement(surf, "init_from").text = f"{package.asset_name}_img"
        newp2 = ET.SubElement(prof, "newparam", sid="tex_sampler")
        samp = ET.SubElement(newp2, "sampler2D")
        ET.SubElement(samp, "source").text = "tex_surface"
        tech = ET.SubElement(prof, "technique", sid="common")
        lam = ET.SubElement(tech, "lambert")
        diff = ET.SubElement(lam, "diffuse")
        ET.SubElement(diff, "texture", texture="tex_sampler", texcoord="UVMap")

        lib_mat = ET.SubElement(root, "library_materials")
        mat = ET.SubElement(lib_mat, "material", id=mat_id, name=mat_id)
        ET.SubElement(mat, "instance_effect", url=f"#{mat_id}_eff")

    # Geometry
    mesh = package.mesh
    geom_id = f"{package.asset_name}_geom"
    lib_geom = ET.SubElement(root, "library_geometries")
    geom = ET.SubElement(lib_geom, "geometry", id=geom_id, name=mesh.name)
    m_el = ET.SubElement(geom, "mesh")

    # Positions
    pos_src = ET.SubElement(m_el, "source", id=f"{geom_id}_pos")
    ET.SubElement(pos_src, "float_array", id=f"{geom_id}_pos_arr", count=str(mesh.vertex_count * 3)).text = _fmt_floats(mesh.positions)
    pos_tc = ET.SubElement(pos_src, "technique_common")
    pos_acc = ET.SubElement(pos_tc, "accessor", source=f"#{geom_id}_pos_arr", count=str(mesh.vertex_count), stride="3")
    for ax in ("X", "Y", "Z"):
        ET.SubElement(pos_acc, "param", name=ax, type="float")

    # Normals
    has_norms = mesh.has_normals and mesh.face_normal_indices is not None
    if has_norms:
        n_src = ET.SubElement(m_el, "source", id=f"{geom_id}_norm")
        ET.SubElement(n_src, "float_array", id=f"{geom_id}_norm_arr", count=str(mesh.normals.shape[0] * 3)).text = _fmt_floats(mesh.normals)
        n_tc = ET.SubElement(n_src, "technique_common")
        n_acc = ET.SubElement(n_tc, "accessor", source=f"#{geom_id}_norm_arr", count=str(mesh.normals.shape[0]), stride="3")
        for ax in ("X", "Y", "Z"):
            ET.SubElement(n_acc, "param", name=ax, type="float")

    # UVs
    has_uvs = mesh.has_uvs and mesh.face_uv_indices is not None
    if has_uvs:
        uv_src = ET.SubElement(m_el, "source", id=f"{geom_id}_uv")
        ET.SubElement(uv_src, "float_array", id=f"{geom_id}_uv_arr", count=str(mesh.uvs.shape[0] * 2)).text = _fmt_floats(mesh.uvs)
        uv_tc = ET.SubElement(uv_src, "technique_common")
        uv_acc = ET.SubElement(uv_tc, "accessor", source=f"#{geom_id}_uv_arr", count=str(mesh.uvs.shape[0]), stride="2")
        for ax in ("S", "T"):
            ET.SubElement(uv_acc, "param", name=ax, type="float")

    verts_el = ET.SubElement(m_el, "vertices", id=f"{geom_id}_verts")
    ET.SubElement(verts_el, "input", semantic="POSITION", source=f"#{geom_id}_pos")

    tris_el = ET.SubElement(m_el, "triangles", count=str(mesh.face_count), material=mat_id)
    offset = 0
    ET.SubElement(tris_el, "input", semantic="VERTEX", source=f"#{geom_id}_verts", offset=str(offset))
    idx_cols = [mesh.face_vertex_indices.reshape(-1)]
    if has_norms and mesh.face_normal_indices is not None:
        offset += 1
        ET.SubElement(tris_el, "input", semantic="NORMAL", source=f"#{geom_id}_norm", offset=str(offset))
        idx_cols.append(mesh.face_normal_indices.reshape(-1))
    if has_uvs and mesh.face_uv_indices is not None:
        offset += 1
        ET.SubElement(tris_el, "input", semantic="TEXCOORD", source=f"#{geom_id}_uv", offset=str(offset), set="0")
        idx_cols.append(mesh.face_uv_indices.reshape(-1))

    p_arr = np.column_stack(idx_cols).reshape(-1)
    ET.SubElement(tris_el, "p").text = _fmt_ints(p_arr)

    # Optional Skin Controller
    ctrl_id = f"{package.asset_name}_skin"
    has_skin = isinstance(package.skeleton, BentoSkeleton) and package.weights is not None
    if has_skin:
        skel: BentoSkeleton = package.skeleton  # type: ignore[assignment]
        weights: WeightData = package.weights  # type: ignore[assignment]
        try:
            weights, _joint_index_remap = compact_weight_palette(
                weights,
                max_joints=SL_MAX_JOINTS_PER_MESH_OBJECT,
                required_bone_names=SL_VIEWER_LEGACY_REQUIRED_JOINTS,
            )
        except Exception as exc:
            raise ExportError(f"Cannot build Second Life mesh joint palette: {exc}") from exc
        missing_required = sorted(set(weights.bone_names) - set(skel.bones))
        if missing_required:
            raise ExportError(
                "Required skin joints are absent from the exported skeleton: "
                + ", ".join(missing_required[:12])
            )
        lib_ctrl = ET.SubElement(root, "library_controllers")
        ctrl = ET.SubElement(lib_ctrl, "controller", id=ctrl_id, name=ctrl_id)
        skin = ET.SubElement(ctrl, "skin", source=f"#{geom_id}")
        ET.SubElement(skin, "bind_shape_matrix").text = _fmt_collada_matrix(np.eye(4, dtype=np.float32))

        j_src = ET.SubElement(skin, "source", id=f"{ctrl_id}_joints")
        ET.SubElement(j_src, "Name_array", id=f"{ctrl_id}_joints_arr", count=str(len(weights.bone_names))).text = " ".join(weights.bone_names)
        j_tc = ET.SubElement(j_src, "technique_common")
        j_acc = ET.SubElement(j_tc, "accessor", source=f"#{ctrl_id}_joints_arr", count=str(len(weights.bone_names)), stride="1")
        ET.SubElement(j_acc, "param", name="JOINT", type="name")

        inv_mats = []
        for bname in weights.bone_names:
            gmat = skel.bones[bname].global_transform if bname in skel.bones else np.eye(4, dtype=np.float32)
            try:
                inv_mats.append(np.linalg.inv(gmat.astype(np.float64)).astype(np.float32))
            except np.linalg.LinAlgError as exc:
                raise ExportError(f"Bone '{bname}' has a singular bind matrix.") from exc
        ibm_arr = np.stack(inv_mats, axis=0)
        ibm_src = ET.SubElement(skin, "source", id=f"{ctrl_id}_ibm")
        ET.SubElement(ibm_src, "float_array", id=f"{ctrl_id}_ibm_arr", count=str(len(weights.bone_names) * 16)).text = _fmt_floats(np.transpose(ibm_arr, (0, 2, 1)))
        ibm_tc = ET.SubElement(ibm_src, "technique_common")
        ibm_acc = ET.SubElement(ibm_tc, "accessor", source=f"#{ctrl_id}_ibm_arr", count=str(len(weights.bone_names)), stride="16")
        ET.SubElement(ibm_acc, "param", name="TRANSFORM", type="float4x4")

        flat_w = weights.vertex_bone_weights.reshape(-1)
        w_src = ET.SubElement(skin, "source", id=f"{ctrl_id}_weights")
        ET.SubElement(w_src, "float_array", id=f"{ctrl_id}_weights_arr", count=str(flat_w.size)).text = _fmt_floats(flat_w)
        w_tc = ET.SubElement(w_src, "technique_common")
        w_acc = ET.SubElement(w_tc, "accessor", source=f"#{ctrl_id}_weights_arr", count=str(flat_w.size), stride="1")
        ET.SubElement(w_acc, "param", name="WEIGHT", type="float")

        joints_el = ET.SubElement(skin, "joints")
        ET.SubElement(joints_el, "input", semantic="JOINT", source=f"#{ctrl_id}_joints")
        ET.SubElement(joints_el, "input", semantic="INV_BIND_MATRIX", source=f"#{ctrl_id}_ibm")

        v_count, k = weights.vertex_bone_indices.shape
        vw_el = ET.SubElement(skin, "vertex_weights", count=str(v_count))
        ET.SubElement(vw_el, "input", semantic="JOINT", source=f"#{ctrl_id}_joints", offset="0")
        ET.SubElement(vw_el, "input", semantic="WEIGHT", source=f"#{ctrl_id}_weights", offset="1")
        ET.SubElement(vw_el, "vcount").text = " ".join([str(k)] * v_count)
        w_idx = np.arange(flat_w.size, dtype=np.int32).reshape((v_count, k))
        v_pairs = np.stack([weights.vertex_bone_indices, w_idx], axis=2).reshape(-1)
        ET.SubElement(vw_el, "v").text = _fmt_ints(v_pairs)

    # Visual Scene
    lib_vs = ET.SubElement(root, "library_visual_scenes")
    vs = ET.SubElement(lib_vs, "visual_scene", id="Scene", name="Scene")

    if has_skin and isinstance(package.skeleton, BentoSkeleton):
        skel = package.skeleton
        node_map: Dict[str, ET.Element] = {}
        for bone in skel.traverse_preorder():
            parent_el = vs if bone.parent is None else node_map.get(bone.parent, vs)
            j_node = ET.SubElement(parent_el, "node", id=bone.name, name=bone.name, sid=bone.name, type="JOINT")
            ET.SubElement(j_node, "matrix", sid="transform").text = _fmt_collada_matrix(bone.local_transform)
            node_map[bone.name] = j_node

        mesh_node = ET.SubElement(vs, "node", id=package.asset_name, name=package.asset_name, type="NODE")
        inst_c = ET.SubElement(mesh_node, "instance_controller", url=f"#{ctrl_id}")
        if skel.root_bone:
            ET.SubElement(inst_c, "skeleton").text = f"#{skel.root_bone}"
        if package.diffuse_texture is not None:
            bm = ET.SubElement(inst_c, "bind_material")
            tc = ET.SubElement(bm, "technique_common")
            ET.SubElement(tc, "instance_material", symbol=mat_id, target=f"#{mat_id}")
    else:
        mesh_node = ET.SubElement(vs, "node", id=package.asset_name, name=package.asset_name, type="NODE")
        inst_g = ET.SubElement(mesh_node, "instance_geometry", url=f"#{geom_id}")
        if package.diffuse_texture is not None:
            bm = ET.SubElement(inst_g, "bind_material")
            tc = ET.SubElement(bm, "technique_common")
            ET.SubElement(tc, "instance_material", symbol=mat_id, target=f"#{mat_id}")

    scene = ET.SubElement(root, "scene")
    ET.SubElement(scene, "instance_visual_scene", url="#Scene")

    ET.ElementTree(root).write(dae_path, encoding="utf-8", xml_declaration=True)
    return dae_path



def _split_skinned_mesh_components(package: SLExportPackage) -> list[SLExportPackage]:
    """Split disconnected face components so Viewer position-keyed weight maps cannot alias."""
    mesh = package.mesh
    weights = package.weights
    if not isinstance(package.skeleton, BentoSkeleton) or weights is None or mesh.face_count < 2:
        return [package]
    if weights.vertex_bone_indices.shape[0] != mesh.vertex_count:
        raise ExportError("Cannot split mesh components: skin weight vertex count differs from mesh.")

    parent = np.arange(mesh.vertex_count, dtype=np.int32)
    rank = np.zeros(mesh.vertex_count, dtype=np.int8)

    def find(value: int) -> int:
        while int(parent[value]) != value:
            parent[value] = parent[int(parent[value])]
            value = int(parent[value])
        return value

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a == b:
            return
        if rank[a] < rank[b]:
            a, b = b, a
        parent[b] = a
        if rank[a] == rank[b]:
            rank[a] += 1

    for face in mesh.face_vertex_indices:
        union(int(face[0]), int(face[1]))
        union(int(face[1]), int(face[2]))

    face_groups: dict[int, list[int]] = {}
    for face_index, face in enumerate(mesh.face_vertex_indices):
        face_groups.setdefault(find(int(face[0])), []).append(face_index)

    if len(face_groups) <= 1:
        return [package]

    ordered_groups = sorted(
        face_groups.values(),
        key=lambda indices: int(mesh.face_vertex_indices[np.asarray(indices, dtype=np.int32)].min()),
    )
    components: list[SLExportPackage] = []
    for component_index, face_indices_list in enumerate(ordered_groups):
        face_indices = np.asarray(face_indices_list, dtype=np.int32)
        component_faces = mesh.face_vertex_indices[face_indices]
        used_vertices = np.unique(component_faces.reshape(-1))
        remap = np.full(mesh.vertex_count, -1, dtype=np.int32)
        remap[used_vertices] = np.arange(used_vertices.size, dtype=np.int32)

        component_mesh = MeshData(
            name=f"{mesh.name}_component_{component_index:03d}",
            positions=mesh.positions[used_vertices].copy(),
            uvs=mesh.uvs.copy(),
            normals=mesh.normals.copy(),
            face_vertex_indices=remap[component_faces],
            face_uv_indices=(
                mesh.face_uv_indices[face_indices].copy()
                if mesh.face_uv_indices is not None else None
            ),
            face_normal_indices=(
                mesh.face_normal_indices[face_indices].copy()
                if mesh.face_normal_indices is not None else None
            ),
            group_names=list(mesh.group_names),
            face_group_indices=(
                mesh.face_group_indices[face_indices].copy()
                if mesh.face_group_indices is not None else None
            ),
            material_names=list(mesh.material_names),
            face_material_indices=(
                mesh.face_material_indices[face_indices].copy()
                if mesh.face_material_indices is not None else None
            ),
            source_vertex_indices=(
                mesh.source_vertex_indices[used_vertices].copy()
                if mesh.source_vertex_indices is not None else None
            ),
            source_uv_indices=(
                mesh.source_uv_indices.copy()
                if mesh.source_uv_indices is not None else None
            ),
        )
        component_mesh.validate()
        component_weights = WeightData(
            bone_names=list(weights.bone_names),
            vertex_bone_indices=weights.vertex_bone_indices[used_vertices].copy(),
            vertex_bone_weights=weights.vertex_bone_weights[used_vertices].copy(),
        )
        component_name = (
            package.asset_name if component_index == 0
            else f"{package.asset_name}_component_{component_index:03d}"
        )
        components.append(SLExportPackage(
            mesh=component_mesh,
            diffuse_texture=package.diffuse_texture,
            skeleton=package.skeleton,
            weights=component_weights,
            output_dir=package.output_dir,
            asset_name=component_name,
        ))
    return components


def _merge_component_collada_files(
    component_paths: list[Path],
    output_path: Path,
) -> None:
    """Merge independently skinned component DAE files into one multi-controller DAE."""
    if not component_paths:
        raise ExportError("Cannot merge an empty set of COLLADA components.")
    roots = [ET.parse(path).getroot() for path in component_paths]
    merged_root = roots[0]
    library_tags = (
        "library_images",
        "library_effects",
        "library_materials",
        "library_geometries",
        "library_controllers",
    )
    ns = {"c": COLLADA_NS}
    for source_root in roots[1:]:
        for tag in library_tags:
            qualified_tag = f"{{{COLLADA_NS}}}{tag}"
            source_library = source_root.find(qualified_tag)
            if source_library is None:
                continue
            target_library = merged_root.find(qualified_tag)
            if target_library is None:
                target_library = ET.SubElement(merged_root, qualified_tag)
            target_library.extend(list(source_library))

        target_scene = merged_root.find("c:library_visual_scenes/c:visual_scene", ns)
        source_scene = source_root.find("c:library_visual_scenes/c:visual_scene", ns)
        if target_scene is None or source_scene is None:
            raise ExportError("Cannot merge COLLADA components without visual_scene nodes.")
        for child in list(source_scene):
            if child.attrib.get("type") != "JOINT":
                target_scene.append(child)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(merged_root).write(output_path, encoding="utf-8", xml_declaration=True)


def export_sl_collada(package: SLExportPackage) -> Path:
    """Export a complete SL mesh; disconnected skinned components get independent Viewer models."""
    components = _split_skinned_mesh_components(package)
    if len(components) == 1:
        dae_path = _export_sl_collada_single_mesh(package)
        validate_collada_dae(dae_path)
        write_export_manifest(package, dae_path)
        return dae_path

    output_dir = Path(package.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = output_dir / f".{package.asset_name}_components"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    component_paths: list[Path] = []
    try:
        for component in components:
            component.output_dir = temp_dir
            component_paths.append(_export_sl_collada_single_mesh(component))

        # Component DAE files reference their own texture images by filename.
        for asset in temp_dir.iterdir():
            if asset.is_file() and asset.suffix.lower() not in {".dae"}:
                shutil.copy2(asset, output_dir / asset.name)

        output_path = output_dir / f"{package.asset_name}.dae"
        _merge_component_collada_files(component_paths, output_path)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    validate_collada_dae(output_path)
    write_export_manifest(package, output_path)
    return output_path

def validate_collada_dae(dae_path: str | Path) -> None:
    """Parse and verify exported Collada .dae structure."""
    path = Path(dae_path)
    if not path.is_file():
        raise ExportError(f"Collada file not found: {path}")
    tree = ET.parse(path)
    root = tree.getroot()
    ns = {"c": COLLADA_NS}
    try:
        validate_collada_asset_references(path)
    except (FileNotFoundError, ValueError) as exc:
        raise ExportError(f"Collada asset reference validation failed: {exc}") from exc
    if root.find("c:library_geometries/c:geometry", ns) is None:
        raise ExportError("Collada DAE missing geometry.")
    if root.find("c:library_visual_scenes/c:visual_scene", ns) is None:
        raise ExportError("Collada DAE missing visual_scene.")

    # Structural XML parsing alone is insufficient for skinning: Second Life
    # reads JOINT/IBM arrays and the interleaved vertex_weights stream by index.
    from human2sl.core.collada_viewer_audit import audit_collada_skin_for_viewer
    from human2sl.logging_config import ValidationError

    try:
        audit_collada_skin_for_viewer(path)
    except (ValidationError, ValueError, KeyError, IndexError) as exc:
        raise ExportError(f"Collada Viewer skin audit failed: {exc}") from exc


def export_sl_collada_stub(package: SLExportPackage) -> Path:
    """Backward-compatible alias delegating to autonomous export_sl_collada."""
    return export_sl_collada(package)


def export_mapped_sl_collada(
    mesh: MeshData,
    mapping,
    output_dir: str | Path,
    asset_name: str = "avatar_part",
    diffuse_texture: Optional[TextureData] = None,
    max_influences: int = 4,
) -> Path:
    """Prepare mapped target-bone weights and export a target-pose SL mesh.

    `mesh` must already be in SL coordinates and the SL T-pose. Source-mesh
    deformation is deliberately not inferred here; callers must complete the
    Phase 3 surface/pose normalization before passing geometry to this API.
    """
    from human2sl.core.weight_engine import compute_mapped_bento_weights

    weights = compute_mapped_bento_weights(
        mesh, mapping, max_influences=max_influences
    )
    package = SLExportPackage(
        mesh=mesh,
        diffuse_texture=diffuse_texture,
        skeleton=mapping.sl_skeleton,
        weights=weights,
        output_dir=Path(output_dir),
        asset_name=asset_name,
    )
    validation = validate_sl_export_package(package)
    if not validation.is_valid:
        raise ExportError("; ".join(validation.errors))
    return export_sl_collada(package)
