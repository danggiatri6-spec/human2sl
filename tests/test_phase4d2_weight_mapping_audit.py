from types import SimpleNamespace

import pytest

from human2sl.core.weight_mapping_audit import audit_bento_weight_mapping


def _mapping(entries):
    return SimpleNamespace(entries={
        target: SimpleNamespace(mapping_method=method, mh_source_bones=tuple(sources))
        for target, (sources, method) in entries.items()
    })


def test_audit_detects_one_source_reused_by_multiple_targets():
    mapping = _mapping({
        "mSpine4": (("spine01",), "anatomical_position"),
        "mChest": (("spine01",), "anatomical_position"),
        "mHead": (("head",), "alias_match"),
        "mTail": ((), "unmappable"),
    })
    report = audit_bento_weight_mapping(mapping, {"spine01", "head"})
    assert report.unresolved_source_bones == ["spine01"]
    assert report.one_to_many_conflicts[0].target_bones == ["mChest", "mSpine4"]
    assert report.is_weight_transfer_safe is False
    assert report.multi_source_targets == {}


def test_audit_accepts_explicit_resolution_and_reports_multi_source_target():
    mapping = _mapping({
        "mChest": (("spine01", "spine02"), "multi_source"),
        "mHead": (("head",), "alias_match"),
        "mSpine4": (("spine01",), "anatomical_position"),
    })
    report = audit_bento_weight_mapping(
        mapping,
        {"spine01", "spine02", "head"},
        explicit_resolutions={"spine01": "mChest"},
    )
    assert report.resolved_source_targets["spine01"] == "mChest"
    assert report.unresolved_source_bones == []
    assert report.multi_source_targets["mChest"] == ["spine01", "spine02"]
    assert report.is_weight_transfer_safe is True


def test_audit_rejects_resolution_to_unrelated_target():
    mapping = _mapping({
        "mChest": (("spine01",), "anatomical_position"),
        "mHead": (("head",), "alias_match"),
    })
    with pytest.raises(ValueError, match="not one of its mapped targets"):
        audit_bento_weight_mapping(
            mapping, {"spine01", "head"},
            explicit_resolutions={"spine01": "mHead"},
        )


def test_audit_reports_missing_source_groups():
    mapping = _mapping({
        "mChest": (("spine01",), "anatomical_position"),
        "mHead": (("head",), "alias_match"),
    })
    report = audit_bento_weight_mapping(mapping, {"spine01"})
    assert report.missing_source_bones == ["head"]
    assert report.is_weight_transfer_safe is False
