# Phase 4D.19 — Viewer-owned avatar root in render palette

## Source finding

The official Second Life skeleton XML has `mPelvis` as its root bone. The
Viewer does not use that as the absolute scene root: `LLAvatarAppearance`
creates an internal `mRoot` joint and attaches the XML skeleton beneath it.
The Viewer skin-palette setup therefore traverses from `mRoot`. When
`mPelvis` is a skin joint, the render data includes the parent `mRoot`
entry followed by the `mPelvis` skin entry.

Source evidence:
- `LLAvatarAppearance::loadSkeletonNode()` adds the skeleton under `mRoot`.
- `LLViewerJointMesh::setupJoint()` inserts the parent render entry and then
  the skin joint.
- `LLSkinJoint::setupSkinJoint()` computes the parent pivot offset from the
  base ancestor, which is `mRoot` for `mPelvis`; `totalSkinOffset(mRoot)`
  is zero because the Viewer-owned root is not a base skin-offset joint.

## Implementation

- Added the synthetic render entry `__viewer_avatar_root__` to represent
  Viewer-owned `mRoot`, with identity world transform and zero parent pivot.
- The actual Bento root bone `mPelvis` remains a valid skin joint; it is no
  longer rejected merely because it has no parent in the XML skeleton.
- The render palette preserves the Viewer order: virtual root first, pelvis
  skin entry second, then remaining joints in depth-first skeleton order.
- Real Head/Upper/Lower integration now builds the Viewer render palette from
  each exported DAE's actual JOINT Name_array and checks that matrix and pivot
  slot counts agree.

## Acceptance boundary

This is a source-aligned CPU simulation of the Viewer render-data and pivot
layout, including its extra avatar root. It does not execute the Viewer GPU
shader, upload the DAE in the Viewer UI, or validate in-world deformation.
