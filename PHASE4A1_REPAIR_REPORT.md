# Phase 4A.1 Skeleton Core Repair

Date: 2026-12-06
Branch: `feat/project-bootstrap`

## Changes made

### Transform correctness
- Skeleton coordinate conversion now transforms global joint positions with the full similarity transform, basis-conjugates global orientations, and derives child-local matrices using the inverse transformed parent matrix.
- The conversion handles non-zero parent rotations and preserves the local/global hierarchy rather than subtracting world positions.
- SL XML local transforms now include the declared per-bone scale.
- `BentoBone.inverse_bind_transform` exposes the inverse bind matrix and raises on singular transforms.

### MakeHuman rig parsing
- Missing, empty, non-integer, and out-of-range joint vertex references now raise a descriptive `ValidationError`.
- Missing joints are no longer silently substituted with the origin.

### Mapping diagnostics
- Misleading `direct_name` classifications were renamed to `alias_match`; anatomical and multi-source mappings remain distinct.
- Rotation error now uses the geodesic angle between proper global rotation matrices.
- Mapping records expose `source_reuse` and a note when one MakeHuman source bone is referenced by multiple SL targets. Such entries must not be treated as a one-to-one weight map.

### Skeleton-level arm pose alignment
- Added `align_makehuman_arms_to_sl_t_pose()`.
- The function returns a copy of the MakeHuman skeleton, rotates each upper-arm descendant subtree (including wrist/hand/finger chains) about the shoulder pivot, and aims the shoulder-to-wrist direction at the corresponding SL T-pose direction.
- Internal segment lengths and descendant relationships are preserved.
- This is a standalone core API; it has **not yet been wired into the full Collada export pipeline**.

## Regression tests added

- Full coordinate conversion with a rotated parent, translation, and matrix round-trip.
- Relative rotation error metric.
- Missing MakeHuman joint rejection.
- Arm/hand subtree T-pose alignment and non-destructive behavior.

## Verification status

- Source changes and tests are committed to `feat/project-bootstrap`.
- **Tests have not been executed in this editing environment.** No claim of pytest success is made here.
- Real MakeHuman asset parsing after strict joint validation remains to be run in the user's project environment.
- Second Life Viewer import/skin validation remains unperformed.
- Full export integration of the new arm alignment API remains outstanding.
