# Phase 4D.21 — Local Viewer importer evidence collector

Added `src/human2sl/core/viewer_import_evidence.py` and a Windows-friendly
CLI wrapper at `tools/verify_viewer_import_evidence.py`.

The collector accepts:
- the exact DAE file attempted in the Viewer;
- the corresponding `SecondLife.log`;
- the DAE-adjacent `*_importer.txt` generated with `ImporterDebugMode=2`;
- an optional Viewer build label.

It records SHA-256 hashes, compares DAE controller count with the Viewer's
imported model count, verifies that every imported model has skin-weight
entries, confirms that debug position/weight sections were captured, and
rejects known fatal rig/parser diagnostics. It writes a machine-readable JSON
evidence report.

Example on Windows:

```powershell
python tools/verify_viewer_import_evidence.py `
  --dae "C:\SLTest\head_phase4d10.dae" `
  --viewer-log "$env:APPDATA\SecondLife\logs\SecondLife.log" `
  --importer-log "C:\SLTest\head_phase4d10.dae_importer.txt" `
  --viewer-build "Second Life 7.x" `
  --output "C:\SLTest\head-viewer-evidence.json"
```

The collector deliberately never sets `viewer_import_verified` to true.
Passing log checks proves that the Viewer parsed the file and produced
consistent importer diagnostics; it does not prove that the visual preview
looks correct, that an upload was accepted by the server, or that the mesh
deforms correctly in-world. Those remain separate manual acceptance gates.
