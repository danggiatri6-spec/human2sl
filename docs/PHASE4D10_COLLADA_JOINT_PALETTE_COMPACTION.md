# Phase 4D.10 — Per-mesh COLLADA joint-palette compaction

## Problem found in the exporter

Before this phase, `export_sl_collada` serialized every entry in
`WeightData.bone_names` into the COLLADA `Name_array`, even when a bone
had no positive vertex weight in that mesh. It also serialized the original
joint indices unchanged. A full Bento palette could therefore exceed the
Second Life per-mesh skin-joint limit despite a mesh using only a subset.

## Implementation

- `compact_weight_palette` builds a stable palette from bone indices that
  occur in slots with strictly positive weights, then can append explicitly
  required Viewer rig joints that have no positive influences.
- The old-index to compact-index map is explicit and returned to callers.
- Positive influence names and weights are preserved exactly; per-vertex
  weight sums and the four-influence validation are rechecked.
- Zero-weight slots referencing removed joints are redirected to compact
  index 0, with their weight remaining exactly zero. This is a harmless
  placeholder because the slot contributes no deformation.
- More than 110 positively-used joints is a hard error. No influence is
  silently dropped and no weight is truncated.
- `export_sl_collada` compacts a local export copy before writing JOINT names,
  inverse bind matrices, and vertex JOINT indices. The source
  `SLExportPackage.weights` and full Bento skeleton remain unchanged.
- The full skeleton hierarchy is still emitted in the visual scene; the
  compacted 110-or-fewer list is the mesh controller's actual skin-joint
  palette.

## Tests

`tests/test_weight_palette_compaction.py` covers:
- stable compact order and semantic preservation of positive influences;
- remapped indices and zero-weight placeholder behavior;
- exactly 110 joints accepted and 111 rejected;
- empty positive-influence data, duplicate names, and invalid indices.

## Real-region export validation

The pinned-asset Head/Upper/Lower integration test now continues beyond compaction:
- exports each official SL region mesh to a real COLLADA 1.4.1 file using the transferred MakeHuman weights and official Bento skeleton;
- parses the generated DAE and validates its geometry and visual-scene structure;
- checks the exported JOINT array count against the compact palette and the 110-joint ceiling;
- writes per-region export manifests into the CI diagnostics artifact, explicitly marking Viewer upload verification as false.

This proves that the real-asset conversion pipeline can emit structurally valid COLLADA files. It is not proof that Second Life Viewer accepts or deforms them correctly.

## Acceptance boundary

This phase validates the CPU-side palette compaction and its exporter
integration. It does not establish that an exported COLLADA file imports
correctly in the Second Life Viewer. That still requires real Head, Upper,
and Lower exports and Viewer-side upload/import/rigging verification.

It also does not repair the unresolved Phase 4D.6 geometric weight-transfer
diagnostics, especially the Lower foot/toe bind-space distance failures.
