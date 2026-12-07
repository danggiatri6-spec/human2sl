# Phase 4D.12 — Second Life Viewer COLLADA skin import audit

## Source contract reviewed

The audit is based on the public Second Life Viewer model-preview importer
(`LLFloaterModelPreview.cpp`) and COLLADA 1.4.1 skin-controller semantics.

The Viewer importer:
- reads the skin JOINT source from a `Name_array` (or IDREF array) and stores
  names in the same positional order as the skin palette;
- reads inverse-bind matrices as 16-value records using its explicit
  `i + j * 4` float-array indexing;
- reads each vertex's influences from the interleaved `vertex_weights/v`
  stream according to `vcount` and each input's offset;
- ignores joint index `-1`, sorts influences by weight, and keeps up to four
  positive influences before normalizing them;
- requires the controller's referenced geometry, scene skeleton, and
  matching joint nodes to be present for a useful skinned import.

No Viewer source implementation has been copied into human2sl; the audit is
an independent Python validation of the observable file-format contract.

## Implementation

Added `src/human2sl/core/collada_viewer_audit.py`:
- resolves controller-to-geometry and all JOINT / INV_BIND_MATRIX / WEIGHT
  source references;
- verifies JOINT name-array and inverse-bind matrix counts and accessors;
- verifies the 11 required legacy-rig joint names used by the Viewer 26.5
  standard skin-weight upload applicability check;
- decodes matrices using the same documented float-array index order as the
  Viewer importer and verifies inverse-bind × decoded joint-world is identity
  within a small serialization tolerance;
- resolves each JOINT name to a unique scene-node `sid` under the controller's
  declared `skeleton` root, verifies the node `name`, and requires the
  `matrix sid="transform"` path used by the Viewer joint-translation resolver;
- checks vertex_weights count against geometry positions;
- checks offsets, vcount, interleaved v stream length, joint and weight index
  bounds, finite nonnegative weights, 1–4 positive influences, and normalized
  positive weight sums.

`validate_collada_dae` now runs this skin audit automatically. Unskinned
geometry remains valid without a controller.

## Tests and real assets

- Synthetic tests verify normal palette decode and reject corrupted inverse
  bind matrices, malformed vertex-weight streams, and a joint matrix SID that
  the Viewer joint resolver cannot locate.
- The pinned MakeHuman → official SL Head/Upper/Lower integration tests export
  real COLLADA files and run this audit on each file.
- CI manifests now include the audit summary, bind identity error, normalized
  weight error, joint count, and an explicit `viewer_upload_verified: false`.

## Acceptance boundary

A passing audit establishes internal COLLADA consistency against the
inspected Viewer importer contract. It does not prove the Viewer UI loads the
file, that upload validation accepts the rig, or that in-world deformation is
correct. Those remain manual Second Life Viewer acceptance steps.

It also does not resolve the previously documented Lower foot/toe geometric
weight-transfer distance failures. The audit validates serialized skin data;
it does not certify the semantic correctness of every transferred influence.
