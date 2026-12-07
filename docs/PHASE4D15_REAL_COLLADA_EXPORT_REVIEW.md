# Phase 4D.15 — Real COLLADA export manifest review

Reviewed the real Head/Upper/Lower COLLADA outputs uploaded by CI run
`47669958617` (artifact `15996600813`).

| Region | Vertices | Faces | Skin JOINT entries | Scene JOINT nodes | Max influences |
|---|---:|---:|---:|---:|---:|
| Head | 1,132 | 1,844 | 22 | 133 | 4 |
| Upper | 2,211 | 3,688 | 55 | 133 | 4 |
| Lower | 977 | 1,654 | 14 | 133 | 4 |

Independent XML inspection of the downloaded DAE files confirmed:
- all three files contain exactly 133 scene nodes marked `type="JOINT"`;
- Head/Upper/Lower skin JOINT arrays contain 22/55/14 distinct entries;
- all 11 Viewer 26.5 legacy skin-upload names are present in each skin JOINT array;
- no region exceeds the 110 skin-joint-per-mesh limit;
- each manifest reports no more than four influences per vertex.

The distinction is intentional: each COLLADA scene contains the complete 133-joint
Bento skeleton, while each mesh controller references only the compact subset it
needs plus the required legacy joints.

CI run #47669958617 completed the test suite with **123 passed, 13 skipped,
6 warnings**, and successfully uploaded the real diagnostic/DAE artifact.

## What this proves—and what it does not

This is real-asset file-generation and static XML evidence. The CI tests run
the project's Viewer-oriented COLLADA audit over these real exports. The
downloaded artifact manifests themselves do not claim a Viewer UI import.
No SL Viewer model-preview interaction, upload-server acceptance, or in-world
deformation test has yet been performed.
