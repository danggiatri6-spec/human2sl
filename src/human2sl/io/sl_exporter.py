"""Second Life asset export interface."""

from __future__ import annotations

from pathlib import Path

from human2sl.core.export_engine import (
    ExportValidationResult,
    SLExportPackage,
    export_sl_collada,
    validate_sl_export_package,
)


def validate_export(package: SLExportPackage) -> ExportValidationResult:
    """Validate an SLExportPackage before export."""
    return validate_sl_export_package(package)


def export_to_sl(package: SLExportPackage) -> Path:
    """Export an SLExportPackage to Second Life Collada (.dae) format."""
    return export_sl_collada(package)
