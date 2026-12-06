"""Tests for Skeleton, Weight, Morph, and SL Export validation interfaces."""

from pathlib import Path

import numpy as np
import pytest

from human2sl.core.export_engine import SLExportPackage
from human2sl.core.mesh_engine import load_obj
from human2sl.core.models import BoneNode, MorphTargetData, SkeletonData, WeightData
from human2sl.core.morph_engine import validate_morph_target
from human2sl.core.skeleton_engine import validate_skeleton_for_sl
from human2sl.core.texture_engine import create_checker_texture
from human2sl.core.weight_engine import normalize_weights, validate_weights_for_sl
from human2sl.io.sl_exporter import export_to_sl, validate_export
from human2sl.logging_config import ValidationError
from human2sl.specs.sl_spec import SL_BASE_BONES

FIXTURE_OBJ = Path(__file__).parent / "fixtures" / "sample_head.obj"


def test_weight_normalization_and_sl_limit() -> None:
    raw = WeightData(
        bone_names=["mHead", "mNeck"],
        vertex_bone_indices=np.array([[0, 1], [0, 1]], dtype=np.int32),
        vertex_bone_weights=np.array([[2.0, 2.0], [3.0, 1.0]], dtype=np.float32),
    )
    normed = normalize_weights(raw)
    validate_weights_for_sl(normed)
    assert np.allclose(normed.vertex_bone_weights.sum(axis=1), 1.0)


def test_weight_exceeding_4_influences_fails() -> None:
    too_many = WeightData(
        bone_names=["b0", "b1", "b2", "b3", "b4"],
        vertex_bone_indices=np.array([[0, 1, 2, 3, 4]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.2, 0.2, 0.2, 0.2, 0.2]], dtype=np.float32),
    )
    with pytest.raises(ValidationError):
        validate_weights_for_sl(too_many)


def test_skeleton_and_morph_validation() -> None:
    skel = SkeletonData(
        name="sl_base",
        bones={b: BoneNode(name=b) for b in SL_BASE_BONES},
        root_bone="mPelvis",
    )
    assert validate_skeleton_for_sl(skel) == []

    mesh = load_obj(FIXTURE_OBJ)
    morph = MorphTargetData(name="smile", vertex_deltas=np.zeros_like(mesh.positions))
    validate_morph_target(mesh, morph)


def test_sl_export_validation_and_dae_output(tmp_path: Path) -> None:
    mesh = load_obj(FIXTURE_OBJ)
    pkg = SLExportPackage(mesh=mesh, diffuse_texture=create_checker_texture(1024, 64), output_dir=tmp_path)
    res = validate_export(pkg)
    assert res.is_valid
    assert res.errors == []

    dae_path = export_to_sl(pkg)
    assert dae_path.is_file()
    assert dae_path.suffix == ".dae"
