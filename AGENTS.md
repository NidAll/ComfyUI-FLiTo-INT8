# FLiTo node pack

Keep runtime code, nodes, workflows, conversion and tests in this folder. No ComfyUI core edits, no monkey-patching, no extra dependencies, no network calls at runtime.

- `flito/model.py`: architecture. `flito/runtime.py`: loading, memory, pipeline. `flito/geometry.py`: framing, orientation, PLY. `flito/nodes.py`: V3 nodes.
- `scripts/quantize.py` owns the key names and the folded constants. Change it together with `model.py`.
- Fused residuals need a real `residual_scale` vector on CUDA. Never fold those scales into weights.
- Keep the voxel decoder, output heads and boundary projections in 16 bit: occupancy is a hard threshold.
- Windows are built from integer voxels on the CPU. Do not go back to floating-point window ids or boolean GPU indexing.
- `FLiToModel.load` skips the full load on repeat runs. Whatever `ModelPatcherDynamic.load` resets per run (the `active` and `failed` pin flags) must be set there too.
- Turning a splat means rotating positions, quaternions and spherical harmonics together.
- `tests/test_stages.py` writes the published equations out from upstream tensor names. Keep it independent of `model.py`.

Run `COMFYUI_PATH=... python -m pytest tests` with the ComfyUI interpreter after any change.
