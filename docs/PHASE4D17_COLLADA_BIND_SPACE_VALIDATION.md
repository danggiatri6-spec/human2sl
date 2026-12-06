# Phase 4D.17 — COLLADA bind-space metadata and null influence validation

## New audit gates

The Viewer-oriented COLLADA audit now validates the SL coordinate-space
contract emitted by human2sl before inspecting any skin controller:

- asset unit must be `meter=1`;
- asset up-axis must be `Z_UP`;
- skin `bind_shape_matrix` must decode as a finite identity 4x4 matrix;
- a positive weight may never reference the null JOINT index `-1`.

The last check closes a subtle gap in the prior audit. Previously a positive
weight paired with JOINT index -1 was ignored when calculating the positive
weight sum. That could allow a malformed influence slot to be hidden while
the remaining weights still summed to one. Such a slot is now rejected.

## Tests

Added negative tests that mutate an otherwise valid exported DAE to:
- change the declared unit to 0.01 meters;
- change the up-axis to Y_UP;
- add a translation to bind_shape_matrix;
- set a positive-weight vertex influence's JOINT index to -1.

The existing real Head/Upper/Lower COLLADA pipeline continues to exercise the
valid meter/Z_UP/identity-bind-shape path.

## Acceptance boundary

These checks validate our own SL export contract and catch malformed
COLLADA data before upload. They do not replace parsing/importing the file
inside the actual Second Life Viewer, nor do they establish upload-server
acceptance or in-world deformation correctness.
