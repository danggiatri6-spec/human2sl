import numpy as np
import pytest

from human2sl.core.models import MeshData, MorphTargetData
from human2sl.core.morph_engine import apply_morph_target, validate_morph_target
from human2sl.logging_config import ValidationError


def _mesh():
    return MeshData(
        name="morph_fixture",
        positions=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
        face_vertex_indices=np.zeros((0, 3), dtype=np.int32),
    )


def test_morph_validation_rejects_nonfinite_deltas():
    morph = MorphTargetData(
        name="bad",
        vertex_deltas=np.asarray([[np.nan, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
    )
    with pytest.raises(ValidationError, match="non-finite"):
        validate_morph_target(_mesh(), morph)


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), float("-inf"), 1e300])
def test_apply_morph_rejects_nonfinite_weight(weight):
    morph = MorphTargetData(
        name="move",
        vertex_deltas=np.asarray([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
    )
    with pytest.raises(ValidationError, match="weight must be finite"):
        apply_morph_target(_mesh(), morph, weight=weight)
