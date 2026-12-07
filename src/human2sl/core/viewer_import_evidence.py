"""Local evidence collector for a real Second Life Viewer DAE import attempt.

This verifies captured importer diagnostics, not visual preview correctness,
server upload acceptance, or in-world deformation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


COLLADA_NS = "http://www.collada.org/2005/11/COLLADASchema"
FATAL_MARKERS = (
    "Skinning disabled due to too many joints",
    "Skinning disabled due to unknown joints",
    "Unrecognized joint name",
    "Could not verify controller",
    "ParsingError",
    "ERROR_PARSING",
    "TooManyJoint",
    "UnknownJoints",
    "No visual scene",
    "Invalid position array size",
    "unable to parse bone offsets",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_viewer_import_evidence(
    dae_path: str | Path,
    viewer_log_path: str | Path,
    importer_log_path: str | Path,
    *,
    viewer_build: str = "unspecified",
) -> dict[str, Any]:
    """Compare DAE controllers with Viewer model and importer diagnostics."""
    dae = Path(dae_path)
    viewer_log = Path(viewer_log_path)
    importer_log = Path(importer_log_path)
    for path, label in (
        (dae, "DAE"),
        (viewer_log, "Second Life Viewer log"),
        (importer_log, "Importer debug log"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} file does not exist: {path}")

    root = ET.parse(dae).getroot()
    controller_count = len(root.findall(f".//{{{COLLADA_NS}}}controller"))
    viewer_text = viewer_log.read_text(encoding="utf-8", errors="replace")
    importer_text = importer_log.read_text(encoding="utf-8", errors="replace")

    model_names = re.findall(r"^Model name:\s*(.+)$", importer_text, re.MULTILINE)
    skin_weight_counts = [
        int(value)
        for value in re.findall(
            r"^Skin Weights count:\s*(\d+)\s*$", importer_text, re.MULTILINE
        )
    ]
    position_sections = len(
        re.findall(r"^Positions for model:", importer_text, re.MULTILINE)
    )
    weight_headers = list(re.finditer(r"^Weights for model:\\s*(.+?)\\s*$", importer_text, re.MULTILINE))
    weight_sections = len(weight_headers)
    face_records = [
        {"model": model, "face": int(face), "vertices": int(vertices), "indices": int(indices)}
        for model, face, vertices, indices in re.findall(
            r"^Model:\\s*(.+?)\\s+face\\s+(\\d+)\\s+has\\s+(\\d+)\\s+vertices\\s+and\\s+(\\d+)\\s+indices\\s*$",
            importer_text, re.MULTILINE
        )
    ]
    position_keys = re.findall(
        r"^Positions for model:\\s*(.+?)\\s+face\\s+(\\d+)\\s*$",
        importer_text, re.MULTILINE
    )
    index_keys = re.findall(
        r"^Indices for model:\\s*(.+?)\\s+face\\s+(\\d+)\\s*$",
        importer_text, re.MULTILINE
    )
    face_keys = [(item["model"], str(item["face"])) for item in face_records]
    face_streams_match = (
        bool(face_records)
        and len(face_records) == len(position_keys) == len(index_keys)
        and sorted(face_keys) == sorted(position_keys) == sorted(index_keys)
        and all(item["vertices"] > 0 and item["indices"] > 0 and item["indices"] % 3 == 0
                for item in face_records)
    )
    weight_vertex_counts = []
    for header_index, header in enumerate(weight_headers):
        end = weight_headers[header_index + 1].start() if header_index + 1 < len(weight_headers) else len(importer_text)
        next_model = re.search(r"^Too many models, stopping at 5\\.$|^Model: ", importer_text[header.end():end], re.MULTILINE)
        block_end = header.end() + next_model.start() if next_model else end
        block = importer_text[header.end():block_end]
        weight_vertex_counts.append(len(re.findall(r"^Vertex:\\s*\\d+\\s+Weights:", block, re.MULTILINE)))
    declared_weight_counts = [
        int(value) for value in re.findall(r"^Skin Weights count:\\s*(\\d+)\\s*$", importer_text, re.MULTILINE)
    ]
    weight_map_counts_match = (
        len(weight_vertex_counts) == min(len(declared_weight_counts), 5)
        and weight_vertex_counts == declared_weight_counts[:len(weight_vertex_counts)]
    )
    import_line = re.search(r"^Importing:\s*(.+)$", importer_text, re.MULTILINE)
    imported_path = import_line.group(1).strip() if import_line else None
    imported_name_matches_dae = (
        imported_path is not None
        and Path(imported_path.replace("\\", "/")).name.casefold() == dae.name.casefold()
    )

    # LLModelLoader::dumpDebugData() caps detailed face/position/weight output
    # at five models when ImporterDebugMode=2. The summary above is not capped.
    expected_debug_sections = min(controller_count, 5)
    debug_dump_truncated = "Too many models, stopping at 5." in importer_text

    fatal_matches = sorted(
        {
            marker
            for marker in FATAL_MARKERS
            if marker.casefold() in (viewer_text + "\n" + importer_text).casefold()
        }
    )
    viewer_parser_log_present = (
        "Collada Importer Version:" in viewer_text
        and "Dae version" in viewer_text
    )
    model_count_matches_dae = (
        controller_count > 0 and len(model_names) == controller_count
    )
    skin_weights_present = (
        len(skin_weight_counts) == len(model_names)
        and bool(skin_weight_counts)
        and all(count > 0 for count in skin_weight_counts)
    )
    debug_geometry_dump_present = (
        expected_debug_sections > 0
        and position_sections >= expected_debug_sections
        and weight_sections >= expected_debug_sections
        and (controller_count <= 5 or debug_dump_truncated)
    )
    no_fatal_importer_errors = not fatal_matches
    checks = {
        "viewer_parser_log_present": viewer_parser_log_present,
        "model_count_matches_dae": model_count_matches_dae,
        "imported_dae_name_matches_input": imported_name_matches_dae,
        "skin_weights_present_for_every_model": skin_weights_present,
        "debug_geometry_dump_present": debug_geometry_dump_present,
        "face_position_index_streams_consistent": face_streams_match,
        "skin_weight_map_entries_match_dump": weight_map_counts_match,
        "no_fatal_importer_errors": no_fatal_importer_errors,
    }
    return {
        "schema_version": 2,
        "viewer_build": viewer_build,
        "dae_file": dae.name,
        "dae_sha256": _sha256(dae),
        "viewer_log_file": viewer_log.name,
        "viewer_log_sha256": _sha256(viewer_log),
        "importer_log_file": importer_log.name,
        "importer_log_sha256": _sha256(importer_log),
        "dae_controller_count": controller_count,
        "viewer_model_count": len(model_names),
        "model_names": model_names,
        "imported_dae_path": imported_path,
        "imported_dae_name_matches_input": imported_name_matches_dae,
        "skin_weights_counts": skin_weight_counts,
        "debug_position_sections": position_sections,
        "debug_weight_sections": weight_sections,
        "debug_face_count": len(face_records),
        "debug_face_records": face_records,
        "debug_skin_weight_vertex_counts": weight_vertex_counts,
        "expected_debug_sections": expected_debug_sections,
        "debug_dump_truncated_at_five_models": debug_dump_truncated,
        "fatal_markers": fatal_matches,
        "checks": checks,
        "viewer_import_log_checks_passed": all(checks.values()),
        # Logs alone cannot certify the preview, upload service, or deformation.
        "viewer_preview_manually_verified": False,
        "viewer_import_verified": False,
        "server_upload_verified": False,
        "in_world_deformation_verified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate Second Life Viewer importer logs against a human2sl DAE."
    )
    parser.add_argument("--dae", required=True, type=Path)
    parser.add_argument("--viewer-log", required=True, type=Path)
    parser.add_argument("--importer-log", required=True, type=Path)
    parser.add_argument("--viewer-build", default="unspecified")
    parser.add_argument("--output", type=Path, default=Path("viewer-import-evidence.json"))
    args = parser.parse_args()

    report = build_viewer_import_evidence(
        args.dae,
        args.viewer_log,
        args.importer_log,
        viewer_build=args.viewer_build,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["viewer_import_log_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
