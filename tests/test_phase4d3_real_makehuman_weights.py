"""Integration checks against upstream MakeHuman's real CC0 default weights."""
from pathlib import Path
from types import SimpleNamespace

from human2sl.core.skeleton_mapping import _MH_TO_SL_TABLE
from human2sl.core.weight_mapping_audit import audit_bento_weight_mapping
from human2sl.core.weight_transfer import load_makehuman_weights

FIXTURE = Path(__file__).parent / "fixtures" / "makehuman" / "default_weights.mhw"


def test_real_makehuman_default_weights_match_upstream_base_mesh_vertex_domain():
    weights = load_makehuman_weights(FIXTURE, vertex_count=19158)
    assert weights.metadata["license"] == "CC0"
    assert weights.metadata["version"] == 110
    assert len(weights.groups) == 139
    assert sum(len(indices) for indices, _ in weights.groups.values()) == 57107
    assert max(int(indices.max()) for indices, _ in weights.groups.values()) == 19157


def test_real_makehuman_groups_expose_exact_bento_mapping_gaps_and_conflicts():
    weights = load_makehuman_weights(FIXTURE, vertex_count=19158)
    mapping = SimpleNamespace(entries={
        target: SimpleNamespace(
            mapping_method=method,
            mh_source_bones=tuple(sources),
        )
        for target, (sources, method, _confidence) in _MH_TO_SL_TABLE.items()
    })
    report = audit_bento_weight_mapping(mapping, set(weights.groups))

    # The leg aliases were corrected against the actual upstream rig group names.
    assert report.missing_source_bones == []
    # One-to-many groups are intentionally handed to the geometric bind-space resolver.
    toe_groups = {
        f"toe{digit}-{segment}.{side}"
        for digit in range(1, 6)
        for segment in range(1, 4 if digit > 1 else 3)
        for side in ("L", "R")
    }
    expected_fanouts = {
        "spine01", "head", "eye.L", "eye.R", "foot.L", "foot.R", "jaw",
        "pelvis.L", "pelvis.R", "upperleg02.L", "upperleg02.R",
        "lowerleg02.L", "lowerleg02.R",
    } | toe_groups
    assert set(report.unresolved_source_bones) == expected_fanouts
    assert report.is_weight_transfer_safe is False
