# Phase 4D.18 — Correct custom joint-position rig gate scope

## Finding from real export manifests

The Phase 4D.17 real-asset artifact showed that the complete COLLADA scene
contains all 133 Bento joint nodes for Head, Upper and Lower. However, each
mesh controller intentionally contains only the joints actually used by that
region, plus the 11 legacy skin-upload names:

- Head skin palette: 22 joints
- Upper skin palette: 55 joints
- Lower skin palette: 14 joints

The custom joint-position upload requirement is a scene-skeleton capability,
not a requirement that every one of its 19 joints be weighted by every mesh.
Checking the 19 names against the per-mesh skin JOINT array was therefore
overly strict and produced false negatives for Head and Lower.

## Correction

- `joint_position_scene_gate_passed` now checks the 19 required names against
  all scene JOINT nodes below the declared skeleton roots.
- `missing_joint_position_scene_names` reports only names absent from the
  scene skeleton.
- The 11-name legacy skin-upload requirement remains checked against the
  controller's skin JOINT palette.
- The real Head/Upper/Lower export integration now asserts the 19-name
  scene-skeleton gate passes for all three regions.
- Synthetic tests continue to prove the gates are separate.

## Expected real-asset interpretation

All three regions should report:
- `legacy_rig_ready = true` based on the 11 required skin JOINT names;
- `scene_joint_mapping_complete = true` for the complete 133-node skeleton;
- `joint_position_scene_gate_passed = true` based on the 19 scene names.

This does not mean custom joint-position upload has been implemented or
verified. It only reports that the scene skeleton contains the required
names; custom bind-offset serialization and actual Viewer upload behavior
remain separate work.


## Verified CI evidence

Latest full test run for this correction: **128 passed, 13 skipped, 6
warnings** (run `47671839755`, branch HEAD `45d7802d`).

The downloaded real-asset manifests report:

| Region | Vertices | Skin JOINTs | Scene JOINTs | Legacy gate | 19-name scene gate |
|---|---:|---:|---:|---|---|
| Head | 1,132 | 22 | 133 | pass | pass |
| Upper | 2,211 | 55 | 133 | pass | pass |
| Lower | 977 | 14 | 133 | pass | pass |

All three also report complete scene-joint mapping, maximum four positive
influences, weight-sum error approximately `1.0e-6`, and bind identity error
below `4.5e-16`. These are generated-file and static-audit measurements;
`viewer_import_verified` remains false.
