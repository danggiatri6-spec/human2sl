# Phase 4D.9 — Viewer joint render-data palette

## Implementation

`viewer_palette.py` independently models two Viewer operations:

1. `LLAvatarJointMesh::setupJoint`: traverse the avatar skeleton depth-first,
   match the mesh's requested joint names, and insert a base-skeleton ancestor
   render entry when the previous render entry is not that ancestor.
2. `LLViewerJointMesh::uploadJointMatrices`: keep matrix slots aligned with
   pivot slots; a render entry without a skin joint resets the pivot state,
   while a skin-joint entry uploads a parent pivot when needed and then the
   child pivot. Each pivot is rotated by the corresponding joint matrix's 3x3
   rotation and added to its translation.

## Validation

Synthetic tests cover depth-first ordering, inserted ancestor entries,
consecutive parent/child skin joints, pivot/matrix slot alignment, limit
enforcement, duplicate/missing names, and pivot rotation.

## Limits / next work

- The default limit is 110 entries as an explicit project-side guard; confirm
  against the exact target Viewer build and mesh upload constraints before
  treating it as a protocol invariant.
- Does not apply camera/model-view transforms or transpose/upload GPU matrices.
- Does not yet model the mesh object's position/rotation/scale from
  `LLAvatarJointMesh::setMesh`.
- Does not yet validate real Head/Upper/Lower mesh joint-name lists against
  the official skeleton or perform Viewer end-to-end acceptance.
- No weights or existing conversion behavior are changed.

## Viewer source references

- `LLAvatarJointMesh::setupJoint` and `LLSkinJoint::setupSkinJoint`:
  https://megapahit.org/viewer.git/tree/indra/llappearance/llavatarjointmesh.cpp
- `LLViewerJointMesh::uploadJointMatrices`:
  https://megapahit.org/viewer.git/tree/indra/newview/llviewerjointmesh.cpp
