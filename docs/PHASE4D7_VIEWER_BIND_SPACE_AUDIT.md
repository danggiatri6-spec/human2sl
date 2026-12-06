# Phase 4D.7 — Viewer bind-space semantics audit

## Finding confirmed in Second Life Viewer source

The previous Phase 4D.5/4D.6 geometric resolver treated each XML end vector as the tail of a skinning influence segment. That assumption is not supported by the Viewer implementation and must not be used to calibrate production thresholds.

The Viewer source distinguishes:

- LLJoint::mSkinOffset: describes the skin binding pose; populated from the XML pivot attribute by LLAvatarAppearance::setupBone().
- LLJoint::mEnd: endpoint metadata documented in lljoint.h as relevant to external tools such as Blender and diagnostic display.
- totalSkinOffset(): sums getSkinOffset() along the joint ancestry for base-support joints. LLSkinJoint::setupSkinJoint() uses that value when preparing skin offset matrices.
- The Viewer mesh path also applies the mesh/root transform and combines each joint world matrix with pivot offsets rotated by the joint matrix. Therefore, a raw XML pivot sum is not itself a world-space joint location or a complete inverse-bind matrix.

## Primary source references

- Viewer lljoint.h: https://megapahit.org/viewer.git/tree/indra/llcharacter/lljoint.h?h=26.5
- Viewer llavatarappearance.cpp: https://megapahit.org/viewer.git/tree/indra/llappearance/llavatarappearance.cpp?h=26.5
- Viewer llavatarjointmesh.cpp: https://megapahit.org/viewer.git/tree/indra/llappearance/llavatarjointmesh.cpp
- Viewer llviewerjointmesh.cpp: https://megapahit.org/viewer.git/tree/indra/newview/llviewerjointmesh.cpp
- Second Life avatar skeleton format: https://wiki.secondlife.com/wiki/Avatar_Appearance

## Code change

human2sl.core.bind_space_diagnostics.build_viewer_bind_space_audit reports per-region mesh bounds, joint world origins, local XML pivots, cumulative base-joint skin-offset metadata, and XML end vectors as separate fields. It intentionally does not convert cumulative skin offsets into world-space joint locations, does not use end vectors as skinning segments, and does not change any vertex weights.

## Production consequence

The 0.10m distance gate and Phase 4D.6 foot/toe distances are not calibrated against the Viewer skinning model. They remain diagnostic observations only. Do not relax the threshold or claim that Lower weights are fixed.

Next required step: reproduce the Viewer matrix assembly exactly, including the mesh/root transform, joint world matrices, parent/child pivot offsets, support filtering, and the Viewer matrix multiplication convention. Then re-run Head/Upper/Lower measurements. Only after that should any region-specific distance or confidence threshold be considered.

No COLLADA or Viewer acceptance claim is made by this phase.
