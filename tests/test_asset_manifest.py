import hashlib
import json
from pathlib import Path

import numpy as np

from human2sl.core.asset_manifest import write_export_manifest
from human2sl.core.export_engine import SLExportPackage
from human2sl.core.models import MeshData, WeightData


def _package(tmp_path: Path) -> SLExportPackage:
    mesh = MeshData(
        name="head",
        positions=np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        uvs=np.asarray([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
        face_vertex_indices=np.asarray([[0, 1, 2]], dtype=np.int32),
        face_uv_indices=np.asarray([[0, 1, 2]], dtype=np.int32),
    )
    weights = WeightData(
        bone_names=["mPelvis", "mHead"],
        vertex_bone_indices=np.asarray([[0, 1], [0, 1], [0, 1]], dtype=np.int32),
        vertex_bone_weights=np.asarray([[0.25, 0.75], [1, 0], [0.5, 0.5]], dtype=np.float32),
    )
    return SLExportPackage(mesh=mesh, weights=weights, output_dir=tmp_path, asset_name="head")


def test_manifest_records_mesh_rig_and_sha256(tmp_path):
    package = _package(tmp_path)
    dae = tmp_path / "head.dae"
    dae_bytes = b'<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema"/>'
    dae.write_bytes(dae_bytes)
    manifest_path = write_export_manifest(package, dae)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 1
    assert payload["mesh"] == {
        "name": "head",
        "vertex_count": 3,
        "face_count": 1,
        "uv_count": 3,
        "has_face_uv_indices": True,
    }
    assert payload["rig"]["weight_bone_count"] == 2
    assert payload["rig"]["weight_vertex_count"] == 3
    assert payload["rig"]["max_influences_per_vertex"] == 2
    record = payload["files"][0]
    assert record["path"] == "head.dae"
    assert record["size_bytes"] == len(dae_bytes)
    assert record["sha256"] == hashlib.sha256(dae_bytes).hexdigest()


def test_manifest_is_deterministic_and_excludes_itself(tmp_path):
    package = _package(tmp_path)
    dae = tmp_path / "head.dae"
    dae.write_bytes(b'<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema"/>')
    first = write_export_manifest(package, dae).read_bytes()
    second = write_export_manifest(package, dae).read_bytes()
    assert first == second
    payload = json.loads(second)
    assert [item["path"] for item in payload["files"]] == ["head.dae"]
    assert "manifest.json" not in [item["path"] for item in payload["files"]]


def test_manifest_requires_existing_dae(tmp_path):
    package = _package(tmp_path)
    try:
        write_export_manifest(package, tmp_path / "missing.dae")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected missing DAE to be rejected")


def test_manifest_hashes_every_texture_referenced_by_component_dae(tmp_path):
    package = _package(tmp_path)
    (tmp_path / "head_diffuse.png").write_bytes(b"head")
    (tmp_path / "body_diffuse.png").write_bytes(b"body")
    dae = tmp_path / "head.dae"
    dae.write_text(
        '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">'
        '<library_images>'
        '<image id="head"><init_from>head_diffuse.png</init_from></image>'
        '<image id="body"><init_from>body_diffuse.png</init_from></image>'
        '</library_images></COLLADA>',
        encoding="utf-8",
    )

    payload = json.loads(write_export_manifest(package, dae).read_text(encoding="utf-8"))
    assert [item["path"] for item in payload["files"]] == [
        "body_diffuse.png", "head.dae", "head_diffuse.png"
    ]
    hashes = {item["path"]: item["sha256"] for item in payload["files"]}
    assert hashes["head_diffuse.png"] == hashlib.sha256(b"head").hexdigest()
    assert hashes["body_diffuse.png"] == hashlib.sha256(b"body").hexdigest()
