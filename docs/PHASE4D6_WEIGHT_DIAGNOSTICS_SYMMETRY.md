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
- recomputed weight-sum range/error and per-vertex influence-count bounds.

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
missing bones. The Phase 4D.5 real MakeHuman Head integration remains the
existing end-to-end fixture; this phase does not claim that real Head/Upper/
Lower diagnostics have been generated or that all nine fanout collisions are
resolved.

## Remaining production gates

- Run the diagnostic builder on real Head, Upper and Lower projections and
  commit the resulting measured JSON/Markdown artifacts.
- Validate bilateral vertex correspondences for each region before reporting
  real symmetry statistics.
- Review multi-source target merges independently (especially feet and face).
- Perform isolated joint-rotation deformation tests.
- Integrate COLLADA export and validate in the actual Second Life Viewer.

The report is an audit artifact, not proof of Viewer acceptance.
