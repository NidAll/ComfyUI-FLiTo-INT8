"""Loading, memory management and the image-to-Gaussians pipeline around model.FLiTo."""

import json
import logging

import numpy as np
import torch
from safetensors import safe_open

import comfy.ldm.modules.attention as comfy_attention
import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.utils

from .geometry import to_splat_frame
from .model import FLiTo, GAUSSIANS_PER_VOXEL, IMAGE_SIZE, LATENT_DIM, MAX_VOXELS, NUM_LATENTS

HEAD_CHUNK = 2048  # voxels per output-head slice: 131k Gaussians, about 31 MB in FP32
# Working memory beyond the weights, for ComfyUI builds that place models without DynamicVRAM.
WORKING_MEMORY = 900 << 20


def check_file(path):
    """Reject a wrong file from its header, before reading any weight."""
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata, keys = f.metadata() or {}, set(f.keys())
    config = json.loads(metadata.get("flito_config", "{}"))
    if config.get("version") != 1 or "flow.time_tokens" not in keys:
        raise ValueError(f"{path} is not a converted FLiTo checkpoint. Build one with scripts/quantize.py.")


def pick_attention(name, device):
    """INT8 attention for the long sequences (up to 9662 tokens) when the GPU and kitchen build support it."""
    if name == "pytorch":
        return comfy_attention.attention_pytorch
    ck = comfy.quant_ops.ck
    if device.type == "cuda" and hasattr(ck, "int8_attention_is_available") and ck.int8_attention_is_available(device):
        return comfy_attention.attention_comfy_kitchen_int8
    if name == "int8":
        raise RuntimeError("INT8 attention needs an RTX GPU and a comfy-kitchen build that ships it.")
    return comfy_attention.optimized_attention


def new_output(shape, device):
    """Uninitialized FP32 memory. In RAM it comes from numpy, which asks Linux for huge pages: far fewer page faults."""
    return torch.from_numpy(np.empty(shape, np.float32)) if device.type == "cpu" else torch.empty(shape, device=device)


def copy_out(destinations, sources):
    """Copy GPU results to RAM through one pinned buffer, several times faster than straight into fresh pageable memory."""
    if sources[0].device.type == "cuda" and destinations[0].device.type == "cpu":
        staging = torch.empty(sum(t.numel() for t in sources), pin_memory=True).split([t.numel() for t in sources])
        staging = [s.view(t.shape).copy_(t, non_blocking=True) for s, t in zip(staging, sources)]
        torch.cuda.current_stream(sources[0].device).synchronize()
        sources = staging
    for d, s in zip(destinations, sources):
        d.copy_(s)


class FLiToModel:
    def __init__(self, path, attention="auto", device=None, dtype=None):
        check_file(path)
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        fast_disk = comfy.storage.state_dict_fast_disk(sd)
        self.device = device or mm.get_torch_device()
        self.dtype = dtype or (torch.bfloat16 if mm.should_use_bf16(self.device) else torch.float32)
        self.conv_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.attention = pick_attention(attention, self.device)
        sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata)
        if any(k.endswith(".comfy_quant") for k in sd):
            ops = comfy.ops.mixed_precision_ops({"mixed_ops": True}, self.dtype, disabled=comfy.ops.get_disabled_quant_formats(self.device))
        else:
            ops = comfy.ops.manual_cast
        offload = mm.unet_offload_device()
        stored = sd["occupancy.conv_in.weight"].dtype  # FP16: rounding it to BF16 would lose three bits
        self.model = FLiTo(dtype=self.dtype, device=offload, operations=ops, conv_dtype=stored).eval().requires_grad_(False)
        self.patcher = comfy.model_patcher.CoreModelPatcher(self.model, load_device=self.device, offload_device=offload, fast_disk=fast_disk)
        missing, unexpected = self.model.load_state_dict(sd, strict=False, assign=self.patcher.is_dynamic())
        if missing or unexpected:
            raise ValueError(f"FLiTo checkpoint mismatch: missing {missing[:4]}, unexpected {unexpected[:4]}")
        logging.info("FLiTo: %s attention, %s", self.attention.__name__, self.dtype)

    def is_dynamic(self):
        """Tells ComfyUI's RAM cache (--cache-ram) that the weights are file backed, so it keeps this output like a core model."""
        return self.patcher.is_dynamic()

    def load(self):
        # Preparing a dynamic model again re-copies hundreds of small weights (150 ms) and changes nothing while it is
        # still the last model used. Loading any other model takes the first place in this list.
        loaded = mm.current_loaded_models
        if self.is_dynamic() and loaded and loaded[0].model is self.patcher:
            loaded[0].currently_used = True
            # ComfyUI clears this flag after every node. Without it, our pinned RAM is the first to go when RAM is short.
            pins = self.model.dynamic_pins[self.device]
            pins["active"], pins["failed"] = True, False
            return
        mm.load_models_gpu([self.patcher], memory_required=WORKING_MEMORY)

    def encode_image(self, rgba):
        """(B, 4, 518, 518) premultiplied RGB + alpha to (B, 1374, 1536) conditioning tokens."""
        if rgba.shape[1:] != (4, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"expected a prepared {IMAGE_SIZE}x{IMAGE_SIZE} RGBA image, got {tuple(rgba.shape)}")
        self.load()
        rgba = rgba.to(self.device, torch.float32)
        return torch.cat([self.model.encode_image(x[:, :3], x[:, 3:], self.dtype) for x in rgba.split(1)])

    def generate(self, cond, seed, progress=None):
        """One image's (1, 1374, 1536) tokens to the FP32 latent. The noise comes from the CPU: same seed, same object."""
        self.load()
        noise = torch.randn((1, NUM_LATENTS, LATENT_DIM), generator=torch.Generator().manual_seed(seed))
        return self.model.flow(noise.to(self.device), cond.to(self.device, self.dtype), self.attention, progress)

    def decode(self, latent, sh_degree=3, min_opacity=0.0):
        """Latent to (positions, scales, rotations, opacities, sh) in ComfyUI's splat frame."""
        voxels = self.model.occupied_voxels(latent, self.dtype, self.attention, self.conv_dtype)
        if not 0 < len(voxels) <= MAX_VOXELS:
            raise ValueError(f"FLiTo found {len(voxels)} occupied voxels (it supports 1 to {MAX_VOXELS}). "
                             "Use a clear image of one object and check that the mask covers it.")
        features, centers = self.model.gaussian(latent.to(self.dtype), voxels, self.attention)
        total, done, out = len(voxels) * GAUSSIANS_PER_VOXEL, 0, None
        for x, c in zip(features.split(HEAD_CHUNK), centers.split(HEAD_CHUNK)):
            part = to_splat_frame(*self.model.gaussian.activate(x, c), sh_degree)
            if min_opacity > 0:
                keep = part[3][:, 0] >= min_opacity
                part = [t[keep] for t in part]
            if out is None:
                out = [new_output((total, *t.shape[1:]), mm.intermediate_device()) for t in part]
            n = len(part[0])
            copy_out([t[done:done + n] for t in out], part)
            done += n
        return out if done == total else [t[:done].clone() for t in out]
