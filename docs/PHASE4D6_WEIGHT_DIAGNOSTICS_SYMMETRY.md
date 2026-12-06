# Phase 4D.6 — Weight diagnostics and bilateral audit

## Scope

This phase adds deterministic reporting around the Phase 4D.5 geometric Bento
resolver and a conservative bilateral audit. It does not silently repair weights.

## Diagnostic output

`human2sl.core.weight_diagnostics.build_weight_diagnostic_report` produces a
JSON-compatible schema (version 1) with:

- mesh name and vertex count;
- resolver summary, resolved/ambiguous/out-of-range counts and root fallback;
- per-fanout source group target bones and weighted/resolved/ambiguous/out-of-range
  counts;
- unresolved target vertex indices;
- nearest bone-segment distance min/median/mean/max and closest-target counts;
- recomputed weight-sum range/error and per-vertex influence-count bounds.

The distance distribution is important for distinguishing a semantic fanout
collision from a coordinate-frame or region-registration problem. In
particular, the first real three-region run found zero resolved foot/toe
fanout vertices in Lower; the next calibration step must inspect the measured
segment distances before changing thresholds or mapping policy.

`write_weight_diagnostic_report` writes stable sorted JSON and a Markdown
summary. The writer is deterministic for the same in-memory result.

## Bilateral audit policy

`audit_bilateral_symmetry` requires explicit left/right vertex pairs and
left/right bone-name pairs. It first reflects the left vertex over a selected
axis and rejects geometrically mismatched pairs before comparing corresponding
bone weights. A vertex can occur in only one pair. The function reports
position and weight errors and always reports zero automatic weight changes.

No mirror pairs are inferred from vertex indices. No weights are copied,
averaged, or altered. A later calibration stage may only propose corrections
after a separately validated correspondence dataset and region-specific
evidence exist.

## Validation included

Synthetic tests cover JSON compatibility, deterministic serialization,
geometry-gated symmetry comparisons, mismatched weights, invalid pairs and
missing bones. A real-asset integration test now executes Head, Upper and Lower
independently using the pinned MakeHuman base mesh, MHW weights and rig plus
official SL region meshes and Bento skeleton. Each run writes JSON and Markdown
reports. GitHub Actions uploads these as the
`phase4d6-real-weight-diagnostics` artifact (30-day retention). These runs
prove the pipeline executes and the output weights satisfy normalization and
four-influence constraints; they do not prove that all nine fanout collisions
are semantically resolved.

## Remaining production gates

- Review the measured Head/Upper/Lower JSON/Markdown CI artifact and use the
  per-group counts to determine region-specific follow-up work.
- Validate bilateral vertex correspondences for each region before reporting
  real symmetry statistics.
- Review multi-source target merges independently (especially feet and face).
- Perform isolated joint-rotation deformation tests.
- Integrate COLLADA export and validate in the actual Second Life Viewer.

The report is an audit artifact, not proof of Viewer acceptance.
