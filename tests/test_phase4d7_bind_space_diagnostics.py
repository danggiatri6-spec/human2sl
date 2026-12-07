import numpy as np
import pytest
from human2sl.core.bind_space_diagnostics import build_viewer_bind_space_audit
from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.models import MeshData
from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton, _make_mat4
from human2sl.logging_config import ValidationError


def _skeleton():
    root = BentoBone(
        name="mPelvis", parent=None, children=["mHipLeft"],
        bind_position=(0.0, 0.0, 1.0), pivot=(0.0, 0.0, 1.0),
        end=(0.0, 0.0, 0.2), support="base",
        local_transform=_make_mat4((0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
    )
    child = BentoBone(
        name="mHipLeft", parent="mPelvis", children=[],
        bind_position=(0.1, 0.0, -0.2), pivot=(0.1, 0.0, 0.8),
        end=(0.0, 0.0, -0.3), support="base",
        local_transform=_make_mat4((0.1, 0.0, -0.2), (0.0, 0.0, 0.0)),
    )
    return BentoSkeleton(
        name="test", version="1", coordinate_system=CoordinateSystem.SL_Z_UP,
        bones={"mPelvis": root, "mHipLeft": child}, root_bone="mPelvis",
    )


def test_audit_separates_pivot_skin_offset_from_end_display_vector():
    mesh = MeshData(name="test-mesh", positions=np.asarray([
        [-0.2, -0.1, 0.0], [0.2, 0.1, 1.0],
    ], dtype=np.float32))
    report = build_viewer_bind_space_audit(mesh, _skeleton())
    hip = report["bones"]["mHipLeft"]
    np.testing.assert_allclose(hip["joint_world_origin"], [0.1, 0.0, 0.8], atol=1e-6)
    assert hip["pivot_skin_offset_local"] == [0.1, 0.0, 0.8]
    assert hip["cumulative_base_skin_offset_metadata"] == [0.1, 0.0, 1.8]
    assert hip["end_display_vector_local"] == [0.0, 0.0, -0.3]
    assert hip["end_is_used_as_skinning_segment"] is False
    assert report["interpretation"]["distance_gate_status"] == "not_calibrated"


def test_audit_rejects_non_sl_skeleton():
    mesh = MeshData(name="test", positions=np.zeros((1, 3), dtype=np.float32))
    skeleton = _skeleton()
    skeleton.coordinate_system = CoordinateSystem.MAKEHUMAN_Y_UP
    with pytest.raises(ValidationError, match="SL_Z_UP"):
        build_viewer_bind_space_audit(mesh, skeleton)


@pytest.mark.parametrize(
    ("region", "target_path"),
    [
        ("head", "assets/reference/sl_avatar/head/avatar_head.llm"),
        ("upper", "assets/reference/sl_avatar/upper/avatar_upper_body.llm"),
        ("lower", "assets/reference/sl_avatar/lower/avatar_lower_body.llm"),
    ],
)
def test_real_sl_region_viewer_bind_space_audit(region, target_path, tmp_path):
    from pathlib import Path
    import json
    import os
    from human2sl.core.skeleton_engine import load_sl_bento_skeleton
    from human2sl.io.llm_loader import load_llm

    root = Path(__file__).resolve().parents[1]
    mesh = load_llm(root / target_path)
    skeleton = load_sl_bento_skeleton(root / "assets/reference/sl_avatar/avatar_skeleton.xml")
    report = build_viewer_bind_space_audit(mesh, skeleton)
    output_dir = Path(os.environ.get("HUMAN2SL_DIAGNOSTICS_DIR", str(tmp_path)))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{region}-viewer-bind-space.json"
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\\n", encoding="utf-8")

    assert report["mesh"]["vertex_count"] == mesh.vertex_count
    assert report["skeleton"]["bone_count"] == 133
    assert report["interpretation"]["viewer_skin_offset_source"] == "avatar_skeleton.xml pivot"
    assert all(not bone["end_is_used_as_skinning_segment"] for bone in report["bones"].values())
    assert output_path.is_file()
