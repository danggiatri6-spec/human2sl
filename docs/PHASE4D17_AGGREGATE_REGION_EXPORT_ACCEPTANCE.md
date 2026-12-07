# Phase 4D.17 — Aggregate three-region export acceptance

The CI integration now produces a single `collada/region-export-acceptance.json`
after the real Head, Upper and Lower exports have all completed.

The aggregate gate requires:
- all three region manifests to exist;
- the same 133-joint scene skeleton in each DAE;
- complete scene joint name/SID/transform mapping;
- all 11 legacy standard-skin joint names in every skin palette;
- 11–110 skin JOINT entries per region;
- no more than four positive influences per vertex;
- Viewer-owned avatar-root render entry is present above the XML root bone;
- Viewer render-entry count equals pivot-slot count and exceeds the skin-joint count where helper ancestors are inserted;
- bind identity error below `2e-4` and weight-sum error below `1e-4`;
- explicit `viewer_import_verified: false` to prevent a static file audit
  from being mistaken for an actual Viewer import.

The separate custom 19-joint scene-rig gate is asserted against the full scene
skeleton. All three regions pass because each DAE contains all 133 Bento scene
joints; compact skin palettes do not need to reference every custom joint.

This aggregate artifact is generated only in CI, where the shared diagnostics
directory contains all three parameterized integration-test outputs.
