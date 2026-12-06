# Phase 4D.16 — Viewer audit evidence in real export manifests

The real Head/Upper/Lower CI integration now writes the Viewer-oriented audit
results alongside each COLLADA export manifest. This prevents the artifact
from reporting only mesh size and joint count while hiding the actual checks.

Each region manifest now includes:
- complete scene JOINT node count and scene-joint mapping completeness;
- legacy 11-joint skin-upload readiness and required-joint count;
- custom 19-joint joint-position scene-skeleton gate result and missing names;
- maximum inverse-bind/world-transform identity error;
- maximum per-vertex weight-sum error;
- observed maximum positive influences;
- `viewer_import_verified: false`, which is intentionally never inferred
  from a static XML audit.

The integration test asserts that the real Bento scene joint count matches
the official skeleton, scene mapping is complete, legacy rig names are present,
bind identity and weight-sum errors remain within their gates, and no vertex
exceeds four influences.

This is more useful than a simple pass/fail artifact: consumers can inspect
why a particular region is or is not ready for optional custom joint-position
upload, while standard legacy skin-weight readiness remains separately stated.


## Measured real-asset results (CI artifact 15996691389)

| Region | Scene joints | Skin joints | Legacy 11-name gate | Custom 19-name gate | Max bind identity error | Max weight-sum error |
|---|---:|---:|---|---|---:|---:|
| Head | 133 | 22 | Pass | Not ready (4 arm joints missing) | 4.44e-16 | 1.00e-6 |
| Upper | 133 | 55 | Pass | Pass | 4.44e-16 | 1.00e-6 |
| Lower | 133 | 14 | Pass | Not ready (8 upper-limb joints missing) | 2.22e-16 | 1.00e-6 |

All three are ready under the inspected legacy standard skin-weight name gate.
Only Upper passes the separate custom 19-joint name gate. Head and Lower are
not rejected for standard skin weights; the false custom gate is recorded as
a capability boundary, not silently treated as a skin-weight failure.

CI on HEAD `480424e8`: **123 passed, 13 skipped, 6 warnings**.
