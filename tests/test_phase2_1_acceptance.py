"""Phase 2.1 Acceptance Tests: topology, seam, UV integrity, and malformed-mesh rejection."""

from collections import Counter, deque
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
import pytest

from human2sl.core.models import MeshData
from human2sl.core.split_engine import recombine_head_and_body, split_head_and_body
from human2sl.core.uv_analysis import analyze_mesh_uv_region, analyze_split_uvs
from human2sl.io.makehuman_importer import import_makehuman_obj
from human2sl.logging_config import ValidationError

MH_DATA = Path(r"C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data")
REAL_BASE_OBJ = MH_DATA / "3dobjs" / "base.obj"
FEMALE_TARGET = MH_DATA / "targets" / "macrodetails" / "african-female-young.target"
MALE_TARGET = MH_DATA / "targets" / "macrodetails" / "african-male-young.target"


def _topology_metrics(mesh: MeshData) -> dict:
    fv = mesh.face_vertex_indices
    edge_counts: Counter[Tuple[int, int]] = Counter()
    directed_edges: Set[Tuple[int, int]] = set()
    degen_faces = 0

    for f in fv:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        if a == b or b == c or a == c:
            degen_faces += 1
        p0, p1, p2 = mesh.positions[a], mesh.positions[b], mesh.positions[c]
        if np.linalg.norm(np.cross(p1 - p0, p2 - p0)) < 1e-10:
            degen_faces += 1
        for u, v in ((a, b), (b, c), (c, a)):
            edge_counts[(min(u, v), max(u, v))] += 1
            directed_edges.add((u, v))

    boundary_edges = [e for e, cnt in edge_counts.items() if cnt == 1]
    non_manifold_edges = [e for e, cnt in edge_counts.items() if cnt > 2]
    isolated_verts = mesh.vertex_count - len(set(fv.flatten().tolist()))

    adj: dict[int, List[int]] = {}
    b_verts: Set[int] = set()
    for u, v in boundary_edges:
        b_verts.add(u)
        b_verts.add(v)
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    vis: Set[int] = set()
    loops: List[Tuple[int, bool]] = []
    for bv in b_verts:
        if bv in vis:
            continue
        comp = []
        q = deque([bv])
        vis.add(bv)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in adj.get(cur, []):
                if nb not in vis:
                    vis.add(nb)
                    q.append(nb)
        loops.append((len(comp), all(len(adj[x]) == 2 for x in comp)))

    v2f: dict[int, List[int]] = {}
    for fi, f in enumerate(fv):
        for v in f:
            v2f.setdefault(int(v), []).append(fi)
    fvis: Set[int] = set()
    face_comps = 0
    for fi in range(mesh.face_count):
        if fi in fvis:
            continue
        face_comps += 1
        q = deque([fi])
        fvis.add(fi)
        while q:
            cur = q.popleft()
            for v in fv[cur]:
                for nb in v2f[int(v)]:
                    if nb not in fvis:
                        fvis.add(nb)
                        q.append(nb)

    boundary_directed = [e for e in directed_edges if edge_counts[(min(e[0], e[1]), max(e[0], e[1]))] == 1]

    return {
        "face_components": face_comps,
        "boundary_edge_count": len(boundary_edges),
        "boundary_vertex_count": len(b_verts),
        "boundary_loops": loops,
        "non_manifold_edges": len(non_manifold_edges),
        "isolated_vertices": isolated_verts,
        "degenerate_faces": degen_faces,
        "boundary_directed": boundary_directed,
    }


@pytest.mark.skipif(
    not (REAL_BASE_OBJ.is_file() and FEMALE_TARGET.is_file() and MALE_TARGET.is_file()),
    reason="Real MakeHuman female/male assets not present on disk",
)
@pytest.mark.parametrize("target_path", [FEMALE_TARGET, MALE_TARGET])
def test_phase2_1_topology_seam_and_uv_acceptance(target_path: Path) -> None:
    bundle = import_makehuman_obj(REAL_BASE_OBJ, target_paths=[target_path], body_group_only=True)
    src = bundle.mesh
    split = split_head_and_body(src)
    head, body = split.head_mesh, split.body_mesh

    # 1. Topology checks: single component, single closed neck loop, zero defects
    h_topo = _topology_metrics(head)
    b_topo = _topology_metrics(body)
    assert h_topo["face_components"] == 1
    assert b_topo["face_components"] == 1
    assert h_topo["boundary_loops"] == [(56, True)]
    assert b_topo["boundary_loops"] == [(56, True)]
    assert h_topo["non_manifold_edges"] == 0 and b_topo["non_manifold_edges"] == 0
    assert h_topo["isolated_vertices"] == 0 and b_topo["isolated_vertices"] == 0
    assert h_topo["degenerate_faces"] == 0 and b_topo["degenerate_faces"] == 0

    # 2. Seam checks: directed boundary edges match in opposite orientation, normals match
    assert head.source_vertex_indices is not None and body.source_vertex_indices is not None
    h_edges = {(int(head.source_vertex_indices[u]), int(head.source_vertex_indices[v])) for u, v in h_topo["boundary_directed"]}
    b_edges_rev = {(int(body.source_vertex_indices[v]), int(body.source_vertex_indices[u])) for u, v in b_topo["boundary_directed"]}
    assert h_edges == b_edges_rev

    h_norms = head.normals[split.neck_boundary.head_vertex_indices]
    b_norms = body.normals[split.neck_boundary.body_vertex_indices]
    assert np.allclose(np.sum(h_norms * b_norms, axis=1), 1.0, atol=1e-4)

    # Recombination exactness against source mesh
    recombined = recombine_head_and_body(split)
    src_keys = set(map(bytes, np.sort(src.positions[src.face_vertex_indices].round(5), axis=1)))
    rec_keys = set(map(bytes, np.sort(recombined.positions[recombined.face_vertex_indices].round(5), axis=1)))
    assert src_keys == rec_keys

    # 3. UV correspondence & degenerate UV triangle check
    assert head.source_uv_indices is not None and body.source_uv_indices is not None
    assert np.allclose(head.uvs, src.uvs[head.source_uv_indices], atol=1e-6)
    assert np.allclose(body.uvs, src.uvs[body.source_uv_indices], atol=1e-6)

    for m in (src, head, body):
        tris = m.uvs[m.face_uv_indices]
        e1 = tris[:, 1] - tris[:, 0]
        e2 = tris[:, 2] - tris[:, 0]
        areas = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        assert int(np.sum(areas < 1e-10)) == 0

    rep = analyze_split_uvs(split, raster_size=256)
    assert rep.head is not None and rep.body is not None
    assert rep.head.effective_pixels_1024 + rep.body.effective_pixels_1024 == rep.overall.effective_pixels_1024
    assert rep.head.effective_pixels_2048 + rep.body.effective_pixels_2048 == rep.overall.effective_pixels_2048


def test_malformed_meshes_are_rejected() -> None:
    # 1. Zero-height flat mesh cannot be split
    flat = MeshData(
        name="flat",
        positions=np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1]], dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32),
    )
    with pytest.raises(ValidationError):
        split_head_and_body(flat)

    # 2. Out-of-bounds vertex index
    bad_idx = MeshData(
        name="bad_idx",
        positions=np.zeros((3, 3), dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 5]], dtype=np.int32),
    )
    with pytest.raises(ValidationError):
        bad_idx.validate()

    # 3. Mismatched UV face shape
    bad_uv = MeshData(
        name="bad_uv",
        positions=np.zeros((3, 3), dtype=np.float32),
        uvs=np.zeros((3, 2), dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2]], dtype=np.int32),
        face_uv_indices=np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32),
    )
    with pytest.raises(ValidationError):
        bad_uv.validate()

    # 4. Mesh without UVs rejected by UV analysis
    no_uv = MeshData(
        name="no_uv",
        positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        face_vertex_indices=np.array([[0, 1, 2]], dtype=np.int32),
    )
    with pytest.raises(ValidationError):
        analyze_mesh_uv_region(no_uv, "test")
