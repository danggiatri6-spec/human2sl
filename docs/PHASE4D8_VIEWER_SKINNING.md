# Phase 4D.8 — Viewer skin-joint transform reference

## Scope

This phase adds a source-aligned reference implementation for the per-joint
skin-offset preparation in Second Life Viewer. It does **not** claim to produce
the final mesh palette: Viewer palette ordering depends on
`LLJointRenderData` traversal and its parent/child pivot packing.

## Mirrored operations

- `totalSkinOffset(joint)`: sum XML pivot / skin-offset values only for
  `support="base"` joints while walking the complete ancestry.
- `getBaseSkeletonAncestor(joint)`: locate the base-skeleton ancestor used by
  the Viewer when preparing the parent skin offset.
- Negate those accumulated offsets to form root-to-joint and
  root-to-parent-joint skin offsets.
- Rotate the root-to-joint pivot by the joint world matrix's 3x3 rotation and
  add it to the matrix translation, matching the Viewer matrix preparation.

## Explicit limitations

- No final `LLJointRenderData` ordering or shader palette packing.
- No model-view transform; it is a render-camera transform, not a bind-space
  asset transform.
- No claim that mesh object transforms are fully reproduced by this isolated
  per-joint reference.
- No vertex weights are modified.
- No 110-joint palette validation or COLLADA export is added here.

## Sources

- `LLAvatarJointMesh::totalSkinOffset`,
  `LLSkinJoint::setupSkinJoint`, `getBaseSkeletonAncestor`, and
  `LLAvatarJointMesh::setupJoint`:
  https://megapahit.org/viewer.git/tree/indra/llappearance/llavatarjointmesh.cpp
- Pivot rotation and matrix translation in
  `LLViewerJointMesh::uploadJointMatrices`:
  https://megapahit.org/viewer.git/tree/indra/newview/llviewerjointmesh.cpp
- Mesh skin block and inverse bind matrix context:
  https://wiki.secondlife.com/wiki/Mesh/Mesh_Asset_Format

This is a source-aligned transform preparation step, not Second Life Viewer
end-to-end acceptance.
