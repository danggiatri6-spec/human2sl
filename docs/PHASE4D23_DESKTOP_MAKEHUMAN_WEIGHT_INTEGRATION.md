# Phase 4D.23 — Desktop MakeHuman weight integration

## Purpose

The desktop export path previously called `compute_bento_weights()` for every exported mesh. That generated approximate weights even though the repository already contained a MakeHuman MHW parser and a separate real-asset transfer prototype.

This phase connects the desktop export workflow to the authentic source-weight data.

## Transfer path

When both a matching `.mhw` and `.mhskel` are available:

1. Load MHW weights against the complete source OBJ vertex domain.
2. Load the MakeHuman skeleton from the supplied MHSKEL and complete source mesh.
3. Convert that source skeleton with the same MakeHuman-to-SL coordinate transform used for the mesh.
4. Build the MakeHuman-to-Bento correspondence against the bundled SL Bento skeleton.
5. For each final Head/Upper/Lower mesh, use its preserved `source_vertex_indices` to remap the sparse MHW groups onto the exact exported vertex order.
6. Resolve one-to-many source-bone mappings against Bento bind-space geometry.
7. Export the resulting weights and write per-region JSON/Markdown diagnostics.

This stage deliberately uses exact source-vertex provenance rather than a nearest-vertex guess. If provenance is absent, duplicated, or outside the MHW vertex domain, export fails rather than silently assigning weights to the wrong vertices.

## Desktop workflow

- The repository's pinned default MakeHuman `.mhw` and `.mhskel` fixtures are selected automatically for the bundled MakeHuman base model.
- The Windows package includes these fixture files under `tests/fixtures/makehuman`.
- When a custom OBJ is loaded, the bundled fixture pair is cleared. The user must load the matching custom `.mhw` and `.mhskel` files using the new File menu actions.
- A lone MHW or MHSKEL file is rejected; both are required as a matching pair.
- OBJ-only compatibility export still uses the older approximate weight generator. The status bar labels this mode as **approximate fallback weights**; it must not be confused with authentic MHW transfer.

## Conservative fan-out behavior

Known source-group fan-outs are resolved by the Bento bind-space geometry stage. The desktop integration uses diagnostic mode (`strict_fanout=False`): in-range vertices receive a softmax blend across candidate bones even when no single candidate dominates, while out-of-range vertices remain explicitly reported and use the existing root fallback only when no other source group supplies a mapped influence. Strict mode still rejects ambiguous and out-of-range cases.

The desktop helper also applies measured per-group surface-to-rig gates instead of loosening the global limb threshold. The current reference-calibrated values are: head 0.13 m, spine01 0.30 m, jaw 0.20 m, pelvis.L/R 0.25 m, upperleg02.L/R 0.30 m, and lowerleg02.L/R 0.20 m; other groups retain 0.10 m. Each report records the actual gate used for every fan-out group. These values reflect the measured distance from source surface vertices to the corresponding Bento centerline segments in the pinned reference assets and remain subject to visual Viewer validation.

This is not a claim that every fan-out is anatomically solved. Review the per-region ambiguous, soft-assigned, out-of-range, unresolved, and root-fallback counts before treating an export as production-ready.

The transfer does not silently copy or invent source bone weights. It preserves the original sparse group values through source vertex IDs, then applies the existing Bento mapping and influence normalization rules.

## Automated validation

- Unit tests cover exact provenance remapping, invalid/duplicate provenance rejection, sparse group preservation, and geometric fan-out diagnostics.
- Existing desktop end-to-end and UV-relayout export tests remain part of CI.
- CI does not run the Windows executable or the Second Life Viewer.
- `viewer_import_verified`, server upload acceptance, and in-world deformation remain unverified until real Viewer evidence and an in-world test are supplied.

## Important compatibility constraint

A MakeHuman MHW/MHSKEL pair must match the source OBJ's vertex domain and indexing. Matching vertex count alone is not sufficient proof that a custom OBJ is compatible. Use files exported from the same MakeHuman character/topology revision; do not reuse the bundled fixture pair with arbitrary custom meshes.
