# Phase 4D.1 — MakeHuman Weight Parsing and Conservative Bento Transfer

Status: implementation added; automated execution and real-asset validation pending.
Branch: `feat/phase4d1-mh-weight-transfer`
Base: `feat/project-bootstrap` at the current repository head when this branch was created.

## Implemented

- Added `src/human2sl/core/weight_transfer.py`.
- Reads MakeHuman's documented JSON `.mhw` / `.jsonw` structure: a top-level `weights` object whose group values are arrays of `[vertex_index, weight]`.
- Validates vertex index range, integer indices, finite weights in [0, 1], group names, pair shape, and duplicate vertex entries within a group.
- Preserves metadata separately from the sparse group assignments.
- Normalizes overlapping source group assignments per vertex before mapping, then maps only through explicit `SkeletonMappingResult.entries`.
- Supports multi-source-to-one-target entries.
- Rejects one-source-to-many-target ambiguity unless the caller supplies an explicit `source_to_target_overrides` resolution.
- Drops unmapped source groups transparently, renormalizes mapped influences, limits each vertex to the requested SL influence count (maximum from `SL_MAX_BONE_INFLUENCES`), and gives vertices with no mapped influence a full root-bone weight.
- Returns a `WeightTransferReport` with mapped/unmapped groups, fallback counts, and assignment statistics.
- Does not synthesize weights from bone-to-vertex distances.

## Tests added

`tests/test_phase4d1_weight_transfer.py` covers:
- MHW JSON parsing and empty groups;
- malformed pairs, invalid indices, invalid weights, NaN, duplicate entries;
- transfer of source weights and per-vertex normalization;
- root fallback for vertices without surviving mapped groups;
- rejection of ambiguous reused source groups;
- explicit resolution of reused source groups.

## Important limitations — not an end-to-end acceptance

1. The current MakeHuman-to-SL mapping table contains source reuse (for example, shared torso/head sources). The transfer intentionally refuses ambiguous mappings until each reused source is resolved with an explicit override table. This is safer than silently duplicating or guessing deformation weights.
2. This module currently expects the source mesh vertex indexing to match the MHW file. If geometry has been split, reordered, decimated, or remapped, a verified source-vertex provenance map must be applied before transfer.
3. The module has not yet been connected to the Collada exporter.
4. Tests have been added but were not executed in this editing environment.
5. No real MakeHuman `.mhw` file has been run in this environment, and no Second Life Viewer import/animation test has been performed.

## Acceptance gate for the next step

- Run the new tests and the full existing test suite on Windows and CI.
- Load the actual MakeHuman default rig weight file and verify its vertex count against the exact base mesh.
- Produce a machine-readable ambiguity report for all source groups reused by multiple Bento targets.
- Resolve torso, head, face, hand, and toe mappings with explicit evidence; do not guess or split a source weight evenly.
- Only then connect the transfer output to Collada skin controllers and validate deformation in Second Life Viewer.

## Phase 4D.2 mapping audit addition

- Added `weight_mapping_audit.py` to enumerate source-bone fan-out, target multi-source groups, missing source groups and explicit source resolutions.
- Added focused audit tests.
- Explicit resolutions are checked against the actual targets declared by the mapping; selecting an unrelated but existing Bento bone is rejected by the transfer module.
- Parser now converts non-numeric weight values into a domain validation error instead of leaking a Python conversion exception.
- The GitHub Actions workflow now triggers for pull requests targeting `feat/project-bootstrap`; previously it only targeted `main`, so this PR's CI would not have run automatically.

Validation remains pending: no CI result is claimed until GitHub Actions reports a run for the latest head commit.
