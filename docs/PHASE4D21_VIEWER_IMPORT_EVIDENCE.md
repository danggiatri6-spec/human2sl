# Phase 4D.21 — Local Viewer importer evidence collector

Added src/human2sl/core/viewer_import_evidence.py and a Windows-friendly
CLI wrapper at tools/verify_viewer_import_evidence.py.

## Capture procedure

1. Open the exact generated DAE in the Second Life Viewer mesh upload / model
   preview window. Use the same DAE file later passed to the evidence tool.
2. In the Viewer Debug Settings window, find ImporterDebugMode and set its
   U32 value to 2. The Viewer source reads this setting when it creates
   LLModelLoader; mode 2 writes model positions, indices, and skin-weight
   data into the importer debug file.
3. Re-open the DAE in the preview so the importer runs with the setting active.
4. Collect the Viewer SecondLife.log and the generated
   <dae filename>_importer.txt file. The Viewer creates the importer file
   beside the DAE and lowercases the output path.
5. Run the checker:

    python tools/verify_viewer_import_evidence.py ^
      --dae "C:\SLTest\head_phase4d10.dae" ^
      --viewer-log "%APPDATA%\SecondLife\logs\SecondLife.log" ^
      --importer-log "C:\SLTest\head_phase4d10.dae_importer.txt" ^
      --viewer-build "Second Life viewer build/version" ^
      --output "C:\SLTest\head-viewer-evidence.json"

## What is checked

The collector records SHA-256 hashes and verifies:
- Viewer log contains the COLLADA importer and DAE version messages
- importer log names the same DAE file being checked
- number of Model name records equals the DAE controller count
- every imported model has a positive Skin Weights count
- no fewer than the expected detailed geometry sections were captured
- known fatal parser / rigging diagnostics are absent

The detailed debug dump has an important Viewer source limitation:
LLModelLoader::dumpDebugData() writes summary data for every model, but
when ImporterDebugMode=2 it emits detailed face positions, indices, and
weights for at most five models. For files with more than five models it
explicitly writes "Too many models, stopping at 5.". The checker accounts
for this five-model cap rather than incorrectly requiring 32 geometry dumps
for the 32 component controllers in the current Head / Upper / Lower exports.

## Acceptance boundary

The collector deliberately never sets viewer_import_verified to true.
Passing these checks proves that the Viewer parser ran and produced
internally consistent model-count / skin-weight diagnostics. It does not
prove that the preview looks correct, that upload to the SL asset service
succeeded, or that the mesh deforms correctly in-world. Those require
separate visual, server-upload, and in-world acceptance evidence.

The source behavior was audited against Second Life Viewer commit
dafb28b207a4c0f96235a3789f289d5c843025a2:
- indra/llprimitive/llmodelloader.cpp — importer debug file naming,
  model summary, weight counts, and five-model detailed dump cap
- indra/newview/llmodelpreview.cpp — passes ImporterDebugMode into
  the model loader
- indra/llprimitive/lldaeloader.cpp — COLLADA parser version messages
  recorded in the Viewer log
