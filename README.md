# FLiTo for ComfyUI

One image in, a 3D Gaussian splat out, in a single model step. This pack runs [Apple's FLiTo](https://huggingface.co/apple/FLiTo) from one 1.40 GB INT8 file.

```
photo ─► Remove Background ─► FLiTo Encode Image ─► FLiTo Generate Splat ─► Splat to PLY ─► Save Splat
                              DINOv2, cached        30 blocks, 1 step        native SPLAT
                              for new seeds         + voxels + Gaussians     works with every splat node
```

## Install

```sh
cd ComfyUI/custom_nodes
git clone https://github.com/NidAll/ComfyUI-FLiTo-INT8
```

| File | Folder |
| --- | --- |
| [`flito_1step_int8_convrot.safetensors`](https://huggingface.co/NidAll/FLiTo-1step-INT8-ConvRot-ComfyUI) | `models/diffusion_models/` |
| [`birefnet.safetensors`](https://huggingface.co/Comfy-Org/BiRefNet) (for photos) | `models/background_removal/` |

Open `workflows/photo_to_splat.json` for a photo or `workflows/cutout_to_splat.json` for a transparent PNG. No Python packages to install. Built against ComfyUI 0.50.0 and comfy-kitchen 0.2.45.

## Nodes

- **Load FLiTo**: `attention` on auto picks INT8 attention when the GPU has it. Choose `pytorch` to compare.
- **FLiTo Encode Image**: frames the object at 80% of a 518 px square and encodes it. The mask is white on the object. Turn `keep_optical_axis` off when the object sits far from the middle of the photo.
- **FLiTo Generate Splat**: 64 Gaussians per occupied voxel, usually 0.5 to 1.1 million. `sh_degree` 0 drops reflections and 77% of the data. `min_opacity` removes faint Gaussians.
- **Splat to PLY (fast)**: same data as the core node. For 1.07 million Gaussians it took 0.13 s instead of 6.1 s on a 4-core server, with 0.5 GB of extra RAM instead of 3.5 GB.

The output is ComfyUI's own `SPLAT`, so Render Splat, Transform Splat and Splat to Mesh all work.

## What makes it light

- Three upstream files (5.4 GB) become one. Time embeddings, class tokens and voxel query positions are constants for a one-step model, so they are computed once at conversion.
- 288 linear layers are INT8 ConvRot-256 with a per-row clipping search. Norm, SwiGLU and residual run inside the INT8 kernel.
- The voxel decoder and output heads stay in 16 bit, because a small error there removes whole voxels.
- Attention windows are built from integers on the CPU, so the GPU never waits for a sync inside the decoder.
- Output heads run in slices of 2048 voxels, and each slice reaches RAM through one small pinned buffer.
- A new seed skips ComfyUI's model preparation while FLiTo is still the last model used. With the faster copies, that halved the time per run.

## Speed and memory

Measured on an RTX A6000 with its free memory capped at 3.8 GB. ComfyUI ran with DynamicVRAM, `--fast-disk` and `--cache-ram 2`.

| | New seed | New image | Peak VRAM above an idle ComfyUI |
| --- | ---: | ---: | ---: |
| INT8 ConvRot, INT8 attention | **0.43 s** | **0.50 s** | **1.8 GB** |
| INT8 ConvRot, 16-bit attention | 0.47 s | 0.52 s | 1.8 GB |
| BF16 | 0.48 s | 0.54 s | 2.9 GB |

Medians of five, without saving a file. Writing the PLY adds about 0.6 s. The first run after starting ComfyUI took 1.9 s.

INT8 mostly buys memory here. The transformer itself drops from 275 to 217 ms, and the rest of the pipeline is shared. Other GPUs have not been measured. To measure yours, open ComfyUI, put a transparent PNG in `ComfyUI/input` and run this. It unloads whatever model is loaded first:

```sh
python scripts/benchmark.py --image cutout.png --json result.json
```

## Quality

Render PSNR against the same seed in full FP32, two views at 384 px, on the same GPU:

| Input | BF16 | INT8, 16-bit attention | INT8, INT8 attention (auto) |
| --- | ---: | ---: | ---: |
| Mug | 40.8 dB | 39.2 dB | 38.5 dB |
| Bouquet (thin stems, harder) | 32.4 dB | 31.3 dB | 30.9 dB |

INT8 costs 1.5 to 2.3 dB against BF16, and the renders look the same side by side. Two images are a small sample. For the last half decibel, set `attention` to `pytorch`.

## Convert it yourself

```sh
python scripts/quantize.py --flito flito_1step.ckpt --dino model.safetensors \
  --occupancy ss_dec_conv3d_16l8_fp16.safetensors --format int8 --output flito_1step_int8_convrot.safetensors
```

Sources: `apple/FLiTo`, `timm/vit_large_patch14_reg4_dinov2.lvd142m`, `microsoft/TRELLIS-image-large` (`ckpts/`). `--format bf16` writes the unquantized version.

## Tests

```sh
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests
```

Use the ComfyUI interpreter. They run on a CPU in a few seconds and need no weights.

## License

Code: GPL-3.0. Weights: Apple Machine Learning Research Model License, **research only, no commercial use**. Details in `NOTICE` and `licenses/`.
