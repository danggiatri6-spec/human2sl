# Phase 4D.20 — Exact LLDAELoader vertex-weight semantics

## Source audit

This phase tightens the static compatibility audit against the actual Second
Life Viewer COLLADA loader, rather than only validating generic COLLADA rules.

Pinned source inspected: Second Life Viewer
[`dafb28b207a4c0f96235a3789f289d5c843025a2`](https://github.com/secondlife/viewer/commit/dafb28b207a4c0f96235a3789f289d5c843025a2).

Relevant upstream implementation:
- [`LLDAELoader::OpenFile`](https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llprimitive/lldaeloader.cpp)
  reads each influence from the `v` array as two consecutive integers:
  joint index, then weight index. The implementation does not use the
  declared per-input offsets when consuming this stream.
- The same loader builds `LLModel::mSkinWeights` using the imported vertex
  position as the map key. Coincident positions with different weight lists
  therefore cannot be represented independently; a later assignment can
  overwrite an earlier one.
- [`LLModel::LLMeshSkinInfo::fromLLSD`](https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llprimitive/llmodel.cpp)
  drops joint bindings when joint-name and inverse-bind-matrix counts differ.
- [`LLModelLoader::determineRigLegacyFlags`](https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llprimitive/llmodelloader.cpp)
  rejects per-mesh joint palettes exceeding the configured maximum and
  flags unknown joint names.

## Changes in human2sl

- The Viewer audit now requires exactly two `vertex_weights` inputs:
  `JOINT offset=0` and `WEIGHT offset=1`. It rejects otherwise-valid
  COLLADA layouts that this Viewer parser would misread.
- The audit resolves the geometry POSITION source and compares float32
  positions, matching the precision used by the Viewer mesh representation.
- If coincident vertices have different normalized joint/weight signatures,
  validation fails before export acceptance because the Viewer position-keyed
  weight map would overwrite one vertex's weights.
- Coincident vertices with identical skinning signatures remain valid.

## Acceptance boundary

These checks reproduce two source-level data handling constraints. They do
not execute the Viewer binary, preview window, upload service, GPU skinning,
or in-world animation. `viewer_import_verified` must remain false until a
real Viewer import has been performed and its importer log and preview have
been inspected.

## Validation

CI must run the new synthetic regression tests and the pinned real Head,
Upper, and Lower export integration. The real-region exports are expected
to pass the stricter audit without changing their mesh or weight data.
