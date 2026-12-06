# Phase 4D.8 — Classic Viewer skinning and LLM transform reconstruction

## Source findings

The classic LLM path is distinct from modern rigged COLLADA mesh skinning:

- LLM stores packed legacy per-vertex weights and an expanded list of skin-joint names. The integer part selects an entry in the expanded joint list; the fractional part interpolates toward the following entry.
- LLAvatarJointMesh::setMesh() installs LLM position, rotation and scale on the mesh node.
- LLSkinJoint::setupSkinJoint() computes the negative cumulative skin offset for the named joint and its base-skeleton ancestor.
- LLAvatarJointMesh::setupJoint() builds render entries in skeleton traversal order and may insert a base-skeleton ancestor matrix before the joint matrix.
- LLViewerJointMesh::uploadJointMatrices() rotates pivot offsets by the corresponding joint world rotation before applying translation.
- avatar_skeleton.xml pivot is skin offset; end is not the skinning segment.

## Implementation

- MeshData retains the object transform, packed LLM weights and expanded skin-joint names.
- LLM loader reads position/rotation/rotation-order/scale, packed weights and skin-joint names. The documented rotation-order byte is ignored (shipped files use zero).
- Coordinate conversion conjugates the object transform and preserves legacy skin metadata.
- viewer_skinning.py mirrors totalSkinOffset, base-skeleton ancestor selection, classic palette ordering and pivot-corrected joint matrices. Repeated expanded joint names are preserved.
- Mesh object transforms remain separate from the joint palette, matching Viewer mesh-node setup.

## Limits and next validation gate

This phase implements and unit-tests the classic LLM matrix/palette data path; it does not claim complete Viewer parity yet. Shader packed-weight interpolation, exact LLMatrix4 multiplication convention, non-base support edge cases, mesh-node transform interaction with avatar root, and byte-for-byte palette comparison against a running Viewer still require verification.

Do not recalibrate Phase 4D.6 geometric distance thresholds from these results. Next: parse actual official Head/Upper/Lower LLM skin palettes and weights, export matrix/palette diagnostics, compare bind-pose deformation invariance, and validate the exact shader/software skinning path.

Primary references: https://megapahit.org/viewer.git/tree/indra/llappearance/llavatarjointmesh.cpp ; https://megapahit.org/viewer.git/tree/indra/newview/llviewerjointmesh.cpp ; https://megapahit.org/viewer.git/tree/indra/llappearance/llavatarappearance.cpp ; https://wiki.secondlife.com/wiki/Avatar_Appearance

## Real-asset coordinate-frame finding

The first official Head/Upper/Lower diagnostics show each LLM mesh-node object transform translating +9.0 on its Y axis. Applying that transform directly to the mesh vertices places the transformed bounds around Y=8.1–9.8, while the parsed Bento joint-origin bounds are approximately Y=-0.807–0.807. This proves that the LLM mesh-node transform cannot simply be treated as an SL_Z_UP skeleton-world transform. The audit now reports raw LLM vertex bounds and mesh-node-transformed bounds separately and marks the transform frame as unreconciled. Do not feed the transformed bounds into the geometric distance resolver until the Viewer root/mesh coordinate-frame relationship and any unit/basis conversion are reproduced.

The raw LLM vertex bounds, before the mesh-node transform, are already in the same plausible avatar-local range as the Bento skeleton: Head Z=1.623–1.873 m, Upper Z=1.138–1.631 m, Lower Z=-0.006–1.145 m; the skeleton joint-origin Z range is 0.006–1.811 m and Y range is -0.807–0.807 m. This supports keeping raw LLM vertex coordinates as the current geometry-transfer domain while investigating the +9.0 mesh-node offset and its parent/root transform separately. It does not yet prove how the Viewer combines those transforms.
