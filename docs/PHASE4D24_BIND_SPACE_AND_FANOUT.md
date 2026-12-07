# Phase 4D.24 — Bind-space correction and fan-out quality

## Coordinate handedness

The MakeHuman Y-up to SL Z-up basis was corrected so avatar-left maps to SL +Y-left. The old matrix used the opposite sign on the X-to-Y term and had determinant -1 despite a comment claiming a proper rotation. The corrected matrix is a proper rotation with determinant +1 and preserves triangle winding.

Regression tests verify:
- MakeHuman positive-X avatar-left becomes positive SL Y;
- right-side points remain negative SL Y;
- transformed triangle winding agrees with transformed normals.

## Expanded source-to-Bento mapping

The mapping table now includes the intermediate MakeHuman leg groups that were previously omitted:
- `upperleg02.L/R` distributed between SL hip and knee;
- `lowerleg02.L/R` distributed between SL knee and ankle;
- `foot.L/R` also considers the SL knee segment for the upper calf tail;
- pelvis side groups map to pelvis/hip candidates;
- all five MakeHuman toe digits map to the available SL foot/toe chain.

The pinned source skeleton's intermediate leg positions justify the correspondence: upperleg02 lies between the hip and knee; lowerleg02 lies between the knee and ankle. These are geometric fan-outs, not silent one-to-one aliases.

## Soft assignment

For non-strict desktop export, any candidate within its distance gate receives a softmax blend across candidate bones. Low dominant probability is still reported as ambiguous, but no longer discards all candidate weights. Out-of-range vertices remain reported and only fall back to the root if no other mapped source group supplies an influence.

Strict mode continues to reject ambiguous and out-of-range cases.

## Anatomical distance gates

The desktop transfer helper uses measured per-source-group gates for the pinned reference assets:

| Source group | Gate |
|---|---:|
| head | 0.13 m |
| spine01 | 0.30 m |
| jaw | 0.20 m |
| pelvis.L/R | 0.25 m |
| upperleg02.L/R | 0.30 m |
| lowerleg02.L/R | 0.20 m |
| Other groups | 0.10 m |

The gate used is written into each fan-out diagnostic. These are reference-calibrated surface-to-centerline tolerances, not universal guarantees for arbitrary custom meshes.

## Latest automated evidence

- Commit: `b61705e9d5e20c91d6e5ac7a4e44f7b121be0bf6`
- CI: [run #47745441378](https://github.com/danggiatri6-spec/human2sl/actions/runs/47745441378)
- Result: **151 passed, 13 skipped, 25 warnings**
- Artifact: `phase4d23-real-weight-transfer-evidence`, ID `16027946234`

Root-fallback counts from the real MakeHuman source-weight export:

| Region | Vertices | Root fallback | Share |
|---|---:|---:|---:|
| Head | 4,328 | 175 | 4.04% |
| Upper | 5,717 | 92 | 1.61% |
| Lower | 3,459 | 0 | 0.00% |

All three regions have complete source-vertex provenance and source-weight coverage in the automated integration test. Weight normalization and the four-influence limit are validated before COLLADA export.

## Acceptance boundary

These results demonstrate deterministic source-weight transfer, geometric mapping, and structurally valid COLLADA generation for the pinned reference assets. They do not establish correct visual skinning in the Second Life Viewer. Real Viewer import, upload acceptance, and in-world deformation remain unverified.
