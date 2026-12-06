# Research notes: cross-topology skin-weight transfer for human2sl

Research date: 2026-12-06

## Projects and source implementations inspected

### MakeHuman / MPFB 2

- Weight format: `makehumancommunity/mpfb2/docs/fileformats/weights.md`
  - `weights` maps bone/group names to sparse `[vertex_index, weight]` pairs.
  - Multiple groups may contribute to one vertex; the documented load semantics add group values and normalize per vertex.
  - Source: https://github.com/makehumancommunity/mpfb2/blob/master/docs/fileformats/weights.md
- Weight service: `src/mpfb/services/rigservice.py`
  - `apply_weights()` applies sparse groups to a mesh and has explicit replace/merge behavior.
  - Source: https://github.com/makehumancommunity/mpfb2/blob/master/src/mpfb/services/rigservice.py
- Auto transfer operator: `src/mpfb/ui/create_assets/makerig/operators/autotransferweights.py`
  - Matches source/destination bones only when both head and tail positions are within 0.001 Blender units.
  - Then copies the source vertex group's index/weight pairs directly to the destination group.
  - This is useful for same-position rigs and compatible vertex indexing. It is NOT a cross-topology transfer algorithm and must not be used to copy MakeHuman indices onto SL vertices.
  - Source: https://github.com/makehumancommunity/mpfb2/blob/master/src/mpfb/ui/create_assets/makerig/operators/autotransferweights.py
- MeshService documents KDTree proximity queries and mesh extraction:
  - https://github.com/makehumancommunity/mpfb2/blob/master/src/mpfb/services/meshservice.py

### Blender Data Transfer

- Manual: https://docs.blender.org/manual/en/5.4/modeling/modifiers/modify/data_transfer.html
- API mapping options include nearest face interpolation and projected face interpolation.
- The key idea is to locate a source surface element and interpolate its vertex attributes at the closest/projected point. For skinning, the attributes are source bone weights.
- Blender implementation entry points inspected:
  - https://github.com/blender/blender/blob/main/source/blender/modifiers/intern/MOD_datatransfer.cc
  - https://github.com/blender/blender/blob/main/source/blender/editors/object/object_data_transfer.cc
- We independently implement the geometric algorithm in NumPy. No Blender runtime or Blender source code is imported/copied.

### libigl

- Bounded Biharmonic Weights (BBW) API:
  https://github.com/libigl/libigl/blob/main/include/igl/bbw.h
- Tutorial:
  https://libigl.github.io/tutorial/#bounded-biharmonic-weights
- BBW solves for smooth, bounded deformation weights subject to handle/boundary constraints. It is a candidate for a later weight-generation/refinement stage, not a substitute for preserving MakeHuman's authored weights during initial transfer.

### Animation setup transfer research

- "Animation Setup Transfer for 3D Characters", Computer Graphics Forum (2016):
  https://doi.org/10.1111/cgf.12816
- Describes marker-assisted geometric correspondence between distinct character topologies followed by energy minimization/filtering to transfer skeleton and skinning attributes.
- This supports retaining manually validated anatomical landmarks and regional correspondence constraints instead of relying on unconstrained nearest-neighbor matches.

### Second Life Viewer

- COLLADA loader:
  https://github.com/secondlife/viewer/blob/master/indra/llprimitive/lldaeloader.cpp
- Skinning utility:
  https://github.com/secondlife/viewer/blob/master/indra/newview/llskinningutil.cpp
- Skinning utility header:
  https://github.com/secondlife/viewer/blob/master/indra/newview/llskinningutil.h
- Joint limits/constants:
  https://github.com/secondlife/viewer/blob/master/indra/llcharacter/lljoint.h
- The Viewer code consumes joint names, bind-pose matrices and per-vertex skin weights, validates/scrubs invalid joints/weights, and evaluates four influence slots per vertex in its skinning path. The source also defines a 110-joint per-mesh-object palette limit. These are different limits: four influences per vertex versus a bounded number of distinct joints used by one mesh object.

## Technical conclusions for human2sl

1. Do not use MPFB's auto-transfer operator as the core algorithm. Its exact head/tail match and direct group copy assume a much closer rig/vertex domain than MakeHuman-to-SL.
2. Use a real source-surface query for every target vertex, not nearest source vertex and not nearest triangle centroid.
3. Interpolate every source bone's weight on the selected source triangle using barycentric coordinates.
4. Gate candidates by consistent outward normals and maximum projection distance; leave rejected target vertices explicitly unmapped. Do not smear weights across gaps or opposite body surfaces.
5. Normalize source group contributions per source vertex before interpolation, then normalize target vertex rows after interpolation.
6. Keep the semantic MakeHuman-bone-to-Bento-bone mapping as a separate stage from geometric topology transfer.
7. Resolve one-to-many bone correspondences using verified rig semantics and bone-space geometry. Never duplicate one source group onto several target bones or split it 50/50 by default.
8. Apply the Second Life per-vertex influence limit only after semantic mapping and interpolation; retain the strongest valid influences and renormalize.
9. Keep a separate validation for the number of unique joints referenced by each mesh, bind matrices, joint names and viewer-compatible skin data.
10. Later, evaluate a sparse Laplacian/BBW refinement stage only for regions where source weights are missing or objectively poor. Do not overwrite trusted MakeHuman weights globally.

## Code delivered in this branch

- `src/human2sl/core/geometric_weight_transfer.py`
  - Independent AABB BVH for branch-and-bound nearest triangle queries.
  - Exact closest-point-on-triangle projection for each target vertex.
  - Outward-normal alignment and configurable distance/angle rejection.
  - Barycentric interpolation of all source bone weight channels.
  - Per-vertex normalization and sparse MHW-compatible output.
  - Rejected vertices remain empty and are counted by reason; later explicit mapping may apply a root fallback.
- `tests/test_phase4d4_geometric_weight_transfer.py`
  - Tests topology transfer, normalization, opposite-normal rejection, distance rejection and source vertex-domain validation.
  - Also runs an integration test with the repository's real 19,158-vertex MakeHuman `base.obj`, the upstream CC0 `default_weights.mhw`, and official SL `avatar_head.llm`. It splits the head while preserving original vertex provenance, aligns the source region, transfers the real sparse weights, and checks mapped-vertex normalization.
- GitHub Actions run #15 completed: **81 passed, 13 skipped, 6 warnings** (Python 3.11 / Ubuntu).
  - https://github.com/danggiatri6-spec/human2sl/actions/runs/47652806735

## Known remaining work

- Add full real MakeHuman base.obj fixture (or reproducibly fetch and hash-pin it in an integration job) and run the new BVH path on the 19,158-vertex source mesh.
- Benchmark memory/runtime on the real Head/Upper/Lower meshes.
- Replace centroid-shortlist face correspondence in the existing surface correspondence path where exact global nearest-triangle guarantees are required.
- Build and test the semantic one-to-many split/selection policy for the nine audited source groups.
- Integrate the target-topology weights with the Bento mapping and COLLADA exporter.
- Run SL Viewer model preview and representative deformation tests.

## Acceptance boundary

This commit adds the geometric transfer engine and synthetic tests. It does not claim the nine mapping conflicts are solved, does not claim production weights are ready, and does not claim SL Viewer acceptance.
