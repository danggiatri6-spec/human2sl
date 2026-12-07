# Phase 4D.14 — Viewer scene parity and rig capability audit

## Viewer source behavior

The inspected Viewer 26.5 model preview performs a scene-to-joint parity
check separately from the legacy joint-name check:
- it traverses scene nodes identified as joints;
- records their node names;
- resolves joint transform data from each joint node;
- marks scene parity only when every discovered joint has corresponding
  transform data.

The Viewer also has a distinct 19-joint `mMasterJointList` gate for custom
joint-position upload. Passing the 11-joint legacy skin-weight gate does not
mean the custom joint-position upload feature is enabled.

## Implementation

- Added `SL_VIEWER_JOINT_POSITION_REQUIRED_JOINTS` with the exact 19 names
  from the Viewer 26.5 model preview constructor.
- The COLLADA audit now checks every JOINT node under the declared skeleton
  roots, not only the joints referenced by vertex weights.
- Every scene JOINT must have matching non-empty `name` and `sid`, a unique
  name/SID, and a `matrix sid="transform"` that the Viewer can resolve.
- Skin JOINT names must also resolve to these scene nodes.
- Audit output now separates:
  - `legacy_rig_ready`: all 11 names needed for standard skin-weight upload;
  - `scene_joint_mapping_complete`: every scene joint has the expected
    transform node structure;
  - `joint_position_scene_gate_passed`: all 19 names needed by the Viewer custom
    joint-position scene-skeleton gate are present in the scene skeleton. This does not
    validate the alternate bind matrices or certify the custom upload path.

The project currently targets standard skin weights. A false
`joint_position_scene_gate_passed` is an explicit capability boundary, not a
failure of legacy skin-weight upload.

## Acceptance boundary

This is a static source-aligned readiness audit. It does not prove that the
Viewer UI has accepted the file, that a server upload succeeds, or that
in-world deformations are correct. The custom joint-position path remains
unimplemented and needs separate bind-offset and alternate-bind-matrix work.


## Clarification — custom joint-position gate

The 19 required names belong to the COLLADA scene skeleton check. They must
not be required in each mesh controller's skin JOINT palette: a mesh may not
weight elbows or wrists while the complete scene skeleton still contains
those joints. The audit and manifests therefore evaluate this capability
against scene JOINT nodes, separately from the 11-name legacy skin palette.
