# Phase 4D.22 — Viewer importer dump integrity validation

## Scope

This phase strengthens the local evidence collector for Second Life Viewer model-preview imports. It validates the diagnostic dump structure emitted by the pinned Viewer build; it does not replace a real Viewer import.

## Added checks

The collector now cross-checks each detailed model dump for:

- face-summary counts against the captured face-position and face-index records;
- triangle index counts divisible by three;
- detailed skin-weight vertex-entry counts against the model's reported `Skin Weights count`;
- expected detailed model coverage, respecting the Viewer diagnostic five-model cap.

The five-model cap remains intentional: a DAE with more than five controllers must include the Viewer marker `Too many models, stopping at 5.`, and only the first five detailed models can be required to contain full position/index/weight records. Summary and positive skin-weight counts are still required for every imported model.

Negative tests cover malformed face-index counts and disagreement between detailed weight entries and the model summary.

## CI evidence

- Branch: `feat/phase4d7-viewer-bind-space-audit`
- Commit: `a1cb7c494cced019833955f8ae60f24a2cc3e95c`
- Workflow run: [47726099703](https://github.com/danggiatri6-spec/human2sl/actions/runs/47726099703)
- Result: **144 passed, 13 skipped, 25 warnings**
- Real Head/Upper/Lower weight diagnostic artifact: `16019547953`

## Acceptance boundary

This phase validates the consistency of a locally captured Viewer importer diagnostic log against the corresponding DAE. No real Viewer log has been supplied to or verified by CI. Therefore:

- `viewer_import_verified` remains false;
- server upload acceptance remains unverified;
- in-world deformation remains unverified.

The next external acceptance step is still to import the generated Head, Upper, and Lower DAE files in the Windows Second Life Viewer, capture `SecondLife.log` and each DAE-adjacent `*_importer.txt`, and run `tools/verify_viewer_import_evidence.py` against each region.
