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


## Corrected interpretation of the 19-joint gate

The custom joint-position upload gate checks whether the required joints exist
in the COLLADA scene skeleton, not whether every region's skin controller
references all 19 names. All three real exports include the complete 133-joint
Bento scene skeleton, so Head, Upper and Lower all pass this scene-rig gate.
Their skin palettes correctly remain compact (22/55/14 joints).

The previous per-region "missing custom joints" interpretation was incorrect
because it checked the compact skin JOINT array. The code and aggregate CI gate
now use scene JOINT nodes instead.

