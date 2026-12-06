# Phase 4D.9 — Viewer joint render-data palette

## Implementation

`viewer_palette.py` independently models two Viewer operations:

1. `LLAvatarJointMesh::setupJoint`: depth-first avatar-skeleton traversal,
   matching requested mesh skin joints and inserting a base-skeleton ancestor
   render entry when the previous render entry is not that ancestor.
2. `LLViewerJointMesh::uploadJointMatrices`: keep matrix slots aligned with
   pivot slots; a render entry without a skin joint resets the pivot state,
   while a skin-joint entry uploads a parent pivot when needed and then the
   child pivot. Each pivot is rotated by the corresponding joint matrix's 3x3
   rotation and added to its translation.

## Joint-count limit distinction

The current Viewer header declares `LL_MAX_JOINTS_PER_MESH_OBJECT = 110`.
This applies to the mesh object's skin joint count, not to the extra helper
render entries inserted to provide parent pivot matrices. The implementation
therefore enforces the limit on distinct requested mesh joint names, not on
the expanded render-entry count.

Source: https://megapahit.org/viewer.git/tree/indra/llcharacter/lljoint.h?h=26.5

## Validation

Synthetic tests cover depth-first ordering, inserted ancestor entries,
consecutive parent/child skin joints, pivot/matrix slot alignment, the
110-skin-joint limit distinction, duplicate/missing names, and pivot rotation.

## Limits / next work

- Does not apply camera/model-view transforms or transpose/upload GPU matrices.
- Does not yet model the mesh object's position/rotation/scale from
  `LLAvatarJointMesh::setMesh`.
- Does not yet validate actual rigged COLLADA joint lists for Head/Upper/Lower
  or perform SL Viewer end-to-end acceptance.
- No weights or existing conversion behavior are changed.

## Viewer source references

- `LLAvatarJointMesh::setupJoint` and `LLSkinJoint::setupSkinJoint`:
  https://megapahit.org/viewer.git/tree/indra/llappearance/llavatarjointmesh.cpp
- `LLViewerJointMesh::uploadJointMatrices`:
  https://megapahit.org/viewer.git/tree/indra/newview/llviewerjointmesh.cpp
- `LL_MAX_JOINTS_PER_MESH_OBJECT`:
  https://megapahit.org/viewer.git/tree/indra/llcharacter/lljoint.h?h=26.5
