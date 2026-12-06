# Phase 4A.2 — Mapped Rig to Collada Export Integration

Date: 2026-12-06
Branch: `feat/project-bootstrap`

## Implemented

### 1. Mapping and pose preparation handoff
- Renamed all remaining misleading `direct_name` mapping classifications to `alias_match`.
- Added `prepare_makehuman_to_sl_rig()`: it creates a non-destructive arm/hand T-pose-aligned MakeHuman rig, then computes the SL Bento mapping diagnostics against the target skeleton.
- Mapping results now retain left/right arm alignment angles.
- Updated stale Phase 4A tests to expect `alias_match`; added a source-reuse assertion.

### 2. Mapped target-bone weight generation
- Added `compute_mapped_bento_weights()`, which uses only SL target bones with a mapped MakeHuman source.
- The function checks that mapping counts agree with the target skeleton and refuses an empty mapping.
- Its contract is explicit: input geometry must already be in SL coordinates and the SL target pose. It does not fabricate source-mesh deformation or claim to convert source skin weights.

### 3. One-call mapped Collada export
- Added `export_mapped_sl_collada()`: mapped rig result -> target-bone weights -> validated `SLExportPackage` -> Collada 1.4.1.
- Export validation now checks weight vertex count against mesh vertex count, bone index ranges, finite/non-negative weights, duplicate bone names, and bone names present in the exported skeleton.
- Inverse bind matrices and visual-scene joint matrices are serialized in COLLADA column-major order.
- Singular inverse-bind matrices now produce a descriptive export error.

## Regression tests added/updated

- Updated old `direct_name` assertion to `alias_match`.
- Added source-bone reuse diagnostic assertion.
- Added mapped rig -> mapped weights -> Collada export integration test.
- Added COLLADA column-major matrix serialization test.
- Added invalid bone-index rejection test.

## Important scope boundary

This is an integration of the **rig mapping, mapped-weight generation, and Collada export** stages for a mesh that has already been converted to SL coordinates and normalized to the SL T-pose.

It does **not** yet perform source MakeHuman mesh skin deformation using the MakeHuman rig, nor does it transfer MakeHuman's original vertex weights. The existing Phase 3 mesh pose/surface conversion remains responsible for producing target-space geometry. Accurate source skin-weight transfer is still a separate engineering task and must not be inferred from the new mapped-weight helper.

## Verification status

- GitHub Actions run #3 on commit `3c972b8`: **54 passed, 13 skipped, 6 warnings** in 7.78 seconds (Ubuntu, Python 3.11, Qt offscreen).
- The skipped tests include environment-dependent checks; in particular, the real MakeHuman source assets referenced by the Windows-only local path were not available on the Ubuntu runner.
- The passing CI run validates the automated repository suite, including the new mapped-rig-to-Collada integration test and the matrix/weight validation regressions.
- Real MakeHuman asset parsing and the full 133-bone mapping still need a run against the user's local MakeHuman assets.
- Second Life Viewer import and actual in-viewer deformation checks remain outstanding.
