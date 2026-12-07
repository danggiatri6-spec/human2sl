# Phase 4D.13 — Viewer legacy skin-upload rig requirements

## Critical importer finding

The Second Life Viewer 26.5 model uploader's `LLModelPreview::isRigLegacy()`
does not accept an arbitrary partial joint-name list for standard skin-weight
upload. It iterates `mMasterLegacyJointList` and marks the legacy rig valid
only when every required name is present in the controller's JOINT array.

The list is initialized in the Viewer source as these 11 joints:
- `mPelvis`, `mTorso`, `mChest`, `mNeck`, `mHead`
- `mHipRight`, `mKneeRight`, `mFootRight`
- `mHipLeft`, `mKneeLeft`, `mFootLeft`

The same source has a separate 19-joint `mMasterJointList` for custom joint
position upload. That is a different feature and is not required for our
current standard skin-weight path.

Source inspected at Megapahit Viewer commit
`655c2bd33757ce7ad5da2772f2cae8785898cbdb`:
- `indra/newview/llfloatermodelpreview.cpp`: constructor initialization,
  `critiqueRigForUploadApplicability()`, `isRigLegacy()`, and
  `isRigSuitableForJointPositionUpload()`.
- `indra/newview/llfloatermodelpreview.h`: declaration of both master lists.

## Implementation

- Added `SL_VIEWER_LEGACY_REQUIRED_JOINTS` to `sl_spec.py`.
- `compact_weight_palette` now accepts an explicit list of required bones.
  Used influences retain their original stable order; required-but-unused
  joints are appended in deterministic order.
- These extra joints receive valid inverse-bind matrices from the official
  Bento skeleton but no positive vertex weights. Zero-weight slots are not
  fabricated or changed.
- The required names count toward the same 110-joint mesh limit. If used
  influences plus required rig joints exceed 110, export fails explicitly.
- COLLADA export now passes the 11-joint requirement and verifies that every
  resulting name exists in the scene skeleton.
- `audit_collada_skin_for_viewer` rejects a skin palette that would fail the
  Viewer 26.5 legacy-rig name check and reports `legacy_rig_ready`.

## Tests

- Unit tests verify required joints are appended without altering positive
  weights and count toward the 110 limit.
- COLLADA export tests verify all 11 names are serialized and the audit marks
  the legacy rig ready.
- Real Head/Upper/Lower tests run compaction and Viewer-oriented audit using
  the official Bento skeleton and pinned MakeHuman weights.

## Acceptance boundary

This matches the inspected Viewer 26.5 legacy-rig applicability check. It
does not certify every current or third-party Viewer fork, actual UI state,
upload server acceptance, or in-world deformation. Custom joint-position
upload remains a separate path requiring the 19-joint list and additional
bind-offset validation.
