"""Audit MakeHuman-to-Bento bone correspondence before skin-weight transfer.

This module deliberately does not invent anatomical correspondences. It exposes
source-group fan-out, target fan-in and hierarchy mismatches so a reviewed,
explicit resolution table can be produced before weights are exported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from human2sl.core.skeleton_mapping import SkeletonMappingResult


@dataclass
class MappingConflict:
    source_bone: str
    target_bones: list[str]
    severity: str
    reason: str


@dataclass
class MappingAuditReport:
    target_count: int
    mapped_target_count: int
    unmapped_target_count: int
    source_bone_count: int
    one_to_many_conflicts: list[MappingConflict] = field(default_factory=list)
    multi_source_targets: dict[str, list[str]] = field(default_factory=dict)
    missing_source_bones: list[str] = field(default_factory=list)
    resolved_source_targets: dict[str, str] = field(default_factory=dict)
    unresolved_source_bones: list[str] = field(default_factory=list)

    @property
    def is_weight_transfer_safe(self) -> bool:
        return not self.one_to_many_conflicts and not self.missing_source_bones


def audit_bento_weight_mapping(
    mapping: SkeletonMappingResult,
    available_source_bones: set[str],
    *,
    explicit_resolutions: Mapping[str, str] | None = None,
) -> MappingAuditReport:
    """Audit mapping fan-out/fan-in and validate explicit source resolutions."""
    resolutions = dict(explicit_resolutions or {})
    source_to_targets: dict[str, set[str]] = {}
    multi_source: dict[str, list[str]] = {}
    missing: set[str] = set()
    mapped_targets = 0

    for target_name, entry in mapping.entries.items():
        if entry.mapping_method == "unmappable":
            continue
        mapped_targets += 1
        sources = list(entry.mh_source_bones)
        if len(sources) > 1:
            multi_source[target_name] = sorted(sources)
        for source_name in sources:
            if source_name not in available_source_bones:
                missing.add(source_name)
            source_to_targets.setdefault(source_name, set()).add(target_name)

    conflicts: list[MappingConflict] = []
    resolved: dict[str, str] = {}
    unresolved: list[str] = []
    for source_name, targets in sorted(source_to_targets.items()):
        ordered = sorted(targets)
        if len(ordered) <= 1:
            resolved[source_name] = ordered[0]
            continue
        selected = resolutions.get(source_name)
        if selected is not None:
            if selected not in targets:
                raise ValueError(
                    f"Resolution for source bone '{source_name}' selects '{selected}', "
                    f"which is not one of its mapped targets {ordered}."
                )
            resolved[source_name] = selected
            continue
        unresolved.append(source_name)
        conflicts.append(MappingConflict(
            source_bone=source_name,
            target_bones=ordered,
            severity="blocking",
            reason=(
                "One MakeHuman source group feeds multiple SL targets. "
                "Duplicating the same weights would create incorrect deformation; "
                "choose one target or provide a separately validated split policy."
            ),
        ))

    for source_name, target_name in resolutions.items():
        if source_name not in source_to_targets:
            raise ValueError(f"Resolution references unknown or unused source bone '{source_name}'.")
        if target_name not in source_to_targets[source_name]:
            raise ValueError(
                f"Resolution for '{source_name}' selects '{target_name}', which is not one of its mapped targets."
            )

    return MappingAuditReport(
        target_count=len(mapping.entries),
        mapped_target_count=mapped_targets,
        unmapped_target_count=len(mapping.entries) - mapped_targets,
        source_bone_count=len(source_to_targets),
        one_to_many_conflicts=conflicts,
        multi_source_targets=multi_source,
        missing_source_bones=sorted(missing),
        resolved_source_targets=resolved,
        unresolved_source_bones=unresolved,
    )
