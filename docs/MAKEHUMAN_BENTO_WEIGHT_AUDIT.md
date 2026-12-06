# Phase 4D.3 — Real MakeHuman weight asset audit

## Upstream source and vertex-domain proof

The integration fixture is the upstream MakeHuman Community `default_weights.mhw` file, pinned by upstream Git blob SHA `66185806afacf87749be8e5cf6dbf66496b2a6b0` at repository tree revision `a8bc2d54ff0ac92e78ff71431b1023eda42bf482`.

Its companion `base.obj` has upstream blob SHA `d26635e9326e3cca30778fd7b9c00062b03cce09`. Parsing the raw OBJ vertex records gives exactly **19,158 vertices**. The MHW file declares:
- License: CC0
- Format version: 110
- Weight groups: 139
- Sparse assignments: 57,107
- Maximum referenced vertex index: 19,157
- Weight values: finite values in [0.001, 1.0]

The index domain therefore matches the pinned upstream base mesh's [0, 19,157] vertex range. This proves compatibility only with that exact base mesh revision/topology. It does not prove compatibility with a MakeHuman export that has been reordered, subdivided, split, or modified by morph/targets.

## Existing Bento correspondence audit

The current correspondence table references 33 distinct MakeHuman groups across 39 mapped target entries. Four leg aliases in the previous table did not exist in the actual MakeHuman rig/weight file:
- `thigh01.L/R` corrected to `upperleg01.L/R`
- `shin01.L/R` corrected to `lowerleg01.L/R`

After correction, all source groups referenced by the current mapping table exist in the real 139-group MHW file.

### Blocking one-source-to-many-target collisions

These are not safe one-to-one weight assignments. The transfer engine must reject them until a semantically and geometrically justified split/selection policy is implemented and tested:

| MakeHuman group | Current SL target bones |
|---|---|
| `spine01` | `mSpine4`, `mChest` |
| `head` | `mHead`, `mSkull`, `mFaceRoot` |
| `eye.L` | `mEyeLeft`, `mFaceEyeAltLeft` |
| `eye.R` | `mEyeRight`, `mFaceEyeAltRight` |
| `foot.L` | `mAnkleLeft`, `mFootLeft` |
| `foot.R` | `mAnkleRight`, `mFootRight` |
| `toe1-1.L` | `mFootLeft`, `mToeLeft` |
| `toe1-1.R` | `mFootRight`, `mToeRight` |
| `jaw` | `mFaceJaw`, `mFaceChin` |

Do not duplicate weights to every target, and do not split them evenly. For torso/head/face/foot chains, a future split policy must use source and target bone segments, bind-space geometry and vertex location, preserve side symmetry, and be validated with isolated bone rotations.

The table also contains multi-source target entries (feet and lip-center mappings). Those require a separate review because a multi-source merge can be valid only when source semantics and target deformation are compatible.

## Implementation status

- Added the real upstream CC0 `default_weights.mhw` as an offline test fixture, with provenance metadata.
- Added integration tests asserting 139 groups, 57,107 sparse assignments, maximum vertex index 19,157 and the exact mapping collision set.
- Corrected four leg bone aliases to match actual MakeHuman names.
- Parser now rejects boolean weight values as malformed numeric data.
- The test fixture does not include the 1.75 MB base mesh; its upstream immutable blob identity and independently inspected vertex count are recorded above.

## Not yet accepted

- GitHub Actions run #5 completed successfully: **75 passed, 13 skipped, 6 warnings** (Python 3.11, Ubuntu, full repository test suite).
- Run: https://github.com/danggiatri6-spec/human2sl/actions/runs/47651954071
- The real-MHW fixture integration tests are included in that passing run.
- The 9 collision groups remain blocking; no guessed split table is shipped.
- Real weight transfer has not yet been connected to the Collada exporter.
- No SL Viewer import, skinning deformation or animation acceptance has been performed.

**Conclusion:** the upstream real weight format and its source vertex domain are now represented in offline regression coverage. The current mapping table is not yet safe for production weight transfer because it contains 9 one-to-many source collisions.
