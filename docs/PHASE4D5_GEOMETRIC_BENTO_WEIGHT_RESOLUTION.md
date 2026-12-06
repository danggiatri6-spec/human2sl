# Phase 4D.5 — Geometry-aware MakeHuman → Bento weight resolution

## Goal

Resolve the audited one-source-to-many-target mapping collisions only after
MakeHuman weights have been projected onto the actual SL target mesh. This stage
does not copy source vertex indices and does not infer anatomical regions from
bone names alone.

## Research basis

- MPFB 2 auto-transfer: https://github.com/makehumancommunity/mpfb2/blob/master/src/mpfb/ui/create_assets/makerig/operators/autotransferweights.py
  - Its head/tail position matching and direct vertex-group copy are appropriate
    for closely aligned rigs and compatible vertex domains, not this topology change.
- Blender Data Transfer: https://docs.blender.org/manual/en/5.4/modeling/modifiers/modify/data_transfer.html
  - Supports nearest-face and projected-face interpolation. Phase 4D.4 independently
    implemented closest-triangle barycentric transfer without Blender runtime/source.
- libigl BBW: https://github.com/libigl/libigl/blob/main/include/igl/bbw.h
  - Candidate for a later constrained weight-generation/refinement stage; not used
    to replace MakeHuman's authored weights here.
- Second Life Viewer skinning:
  https://github.com/secondlife/viewer/blob/master/indra/newview/llskinningutil.cpp
  - The final output must honor the Viewer-compatible four per-vertex influence
    slots, joint palette and bind-space conventions.

## Implementation

New module: `src/human2sl/core/geometric_bento_weights.py`

1. Builds each Bento bone's bind-space segment from its global bind transform
   and local end vector. It requires the official SL_Z_UP skeleton.
2. Builds source-group fan-out from the existing audited mapping entries.
3. For every projected target-mesh vertex carrying an ambiguous source group,
   computes point-to-segment distance to each candidate Bento bone.
4. Converts negative distances into a normalized softmax distribution using a
   configurable distance temperature. This is geometry-derived; there is no
   fixed 50/50 split.
5. Accepts a fan-out vertex only if its nearest candidate is within the maximum
   segment distance and its dominant probability meets the confidence threshold.
6. Strict mode rejects ambiguous and out-of-range fan-out vertices. Non-strict
   diagnostic mode leaves them unmapped, reports their vertex indices, and uses
   the explicit root fallback for vertices with no surviving mapped influence.
7. Aggregates target influences, keeps the strongest four, and renormalizes.

Defaults are intentionally explicit and configurable:
- distance temperature: 0.012 m
- maximum point-to-segment distance: 0.10 m
- minimum dominant probability: 0.60
- maximum per-vertex influences: SL specification limit of four

These are initial conservative operating parameters, not claims of universal
anatomical constants. Production calibration must be based on per-region
diagnostics and deformation tests.

## Regression coverage

- Synthetic segment geometry and transformed endpoints.
- Nearest-segment preference and normalized geometric soft assignments.
- Equal-distance ambiguity rejection in strict mode.
- Non-strict diagnostic output with explicit unresolved indices and root fallback.
- Rejects non-SL coordinate-space skeletons.
- Real integration test uses the pinned MakeHuman base mesh, pinned
  `default.mhskel`, real CC0 MHW weights, official SL head mesh and official
  133-bone Bento skeleton. It projects the source head weights, then evaluates
  fan-out against real Bento bind segments and validates normalized four-slot
  output.

The pinned rig fixture:
- Upstream revision: `a8bc2d54ff0ac92e78ff71431b1023eda42bf482`
- Blob SHA: `b02cbecae00143856410d7561adf006d83bf9b3e`
- Source: https://github.com/makehumancommunity/makehuman/blob/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data/rigs/default.mhskel

## Acceptance boundary

This phase adds and tests a geometric fan-out resolver. The real-head integration
runs in diagnostic non-strict mode so unresolved vertices remain visible in the
report rather than blocking the diagnostic run. This does NOT mean all nine
fan-out collisions are production-resolved.

Before strict production export:
- Inspect per-source-group resolved/ambiguous/out-of-range counts.
- Calibrate segment distance and probability thresholds separately for spine,
  head/skull/face, eyes, jaw/chin, ankle/foot and toe groups.
- Review multi-source target merges independently.
- Add real Upper/Lower integration and left/right symmetry tests.
- Add bind-pose and isolated-joint rotation/deformation checks.
- Integrate with COLLADA exporter and validate in Second Life Viewer.

No Blender runtime dependency or Blender source code was introduced.
