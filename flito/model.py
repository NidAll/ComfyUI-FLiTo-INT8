"""FLiTo one-step image-to-3D Gaussians, written for ComfyUI ops and comfy-kitchen INT8 kernels.

    image RGBA 518x518
      -> ImageEncoder      DINOv2 ViT-L/14 (4 registers) + learned RGBA patches      1374 x 5120
      -> FlowTransformer   30 joint blocks, one mean-flow step from t=0 to t=1       8192 x 32 latent
      -> VoxelDecoder      16^3 queries -> OccupancyDecoder (conv3d) -> 64^3 grid    N voxels
      -> GaussianDecoder   cross-attention to the latent + windowed attention        64 N Gaussians

Everything that does not depend on the image or the seed is folded into constants by scripts/quantize.py:
the three time embeddings, the class and register tokens, and the voxel query positions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_prefetch
import comfy.ops
from comfy.ops import cast_to_input, linear_input_act

IMAGE_SIZE = 518
NUM_LATENTS = 8192
LATENT_DIM = 32
LATENT_STD, LATENT_MEAN = 1.6464, 0.0661
MAX_VOXELS = 32768
GAUSSIANS_PER_VOXEL = 64
DINO_LAYERS = (4, 11, 17, 23)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sdpa(q, k, v, heads, mask=None):
    q, k, v = (t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2)


def fourier(pos, max_log2, count):
    """[x, sin(x f), cos(x f)] in FP32: the top frequency is 2^12, so half precision would lose the phase."""
    freqs = (2.0 ** torch.linspace(0, max_log2, count)).to(pos.device)
    phase = (pos[..., None] * freqs).flatten(-2)
    return torch.cat((pos, phase.sin(), phase.cos()), -1)


# ---------------------------------------------------------------- image encoder


class ViTBlock(nn.Module):
    def __init__(self, dim, heads, ops, **kw):
        super().__init__()
        self.heads = heads
        self.norm1 = ops.LayerNorm(dim, eps=1e-6, **kw)
        self.qkv = ops.Linear(dim, dim * 3, **kw)
        self.out = ops.Linear(dim, dim, **kw)
        self.attn_scale = nn.Parameter(torch.empty(dim, **kw))
        self.norm2 = ops.LayerNorm(dim, eps=1e-6, **kw)
        self.fc1 = ops.Linear(dim, dim * 4, **kw)
        self.fc2 = ops.Linear(dim * 4, dim, **kw)
        self.mlp_scale = nn.Parameter(torch.empty(dim, **kw))

    def forward(self, x):
        h = sdpa(*self.qkv(self.norm1(x)).chunk(3, -1), self.heads)
        x = linear_input_act(self.out, h, None, residual=x, residual_scale=cast_to_input(self.attn_scale, x))
        h = F.gelu(self.fc1(self.norm2(x)))
        return linear_input_act(self.fc2, h, None, residual=x, residual_scale=cast_to_input(self.mlp_scale, x))


class ImageEncoder(nn.Module):
    def __init__(self, ops, dim=1024, depth=24, heads=16, patches=1369, **kw):
        super().__init__()
        self.prefix = nn.Parameter(torch.empty(1, 5, dim, **kw))
        self.pos_embed = nn.Parameter(torch.empty(1, patches, dim, **kw))
        self.patch_embed = ops.Conv2d(3, dim, 14, stride=14, **kw)
        self.blocks = nn.ModuleList(ViTBlock(dim, heads, ops, **kw) for _ in range(depth))
        self.rgba_prefix = nn.Parameter(torch.empty(1, 5, dim, **kw))
        self.rgba_embed = ops.Conv2d(4, dim, 14, stride=14, **kw)

    def forward(self, rgb, alpha, dtype):
        """rgb is premultiplied by alpha; both are FP32 in [0, 1]."""
        mean, std = (torch.tensor(v, device=rgb.device).view(1, 3, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD))
        rgb = ((rgb - mean) / std).to(dtype)
        x = self.patch_embed(rgb).flatten(2).transpose(1, 2)
        x = torch.cat((cast_to_input(self.prefix, x), x + cast_to_input(self.pos_embed, x)), 1)
        features = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in DINO_LAYERS:
                features.append(x)
        features = torch.cat(features, -1)
        features = F.layer_norm(features.float(), features.shape[-1:]).to(dtype)
        rgba = self.rgba_embed(torch.cat((rgb, alpha.to(dtype)), 1)).flatten(2).transpose(1, 2)
        return torch.cat((features, torch.cat((cast_to_input(self.rgba_prefix, x), rgba), 1)), -1)


# ---------------------------------------------------------------- one-step flow transformer


class FlowBlock(nn.Module):
    """Four INT8 GEMMs with RMSNorm, SwiGLU and the residual fused in, plus one attention."""

    def __init__(self, dim, heads, hidden, ops, **kw):
        super().__init__()
        self.heads = heads
        self.norm1 = ops.RMSNorm(dim, eps=1e-6, **kw)
        self.qkv = ops.Linear(dim, dim * 3, **kw)
        self.q_norm = ops.RMSNorm(dim, eps=1e-8, **kw)
        self.k_norm = ops.RMSNorm(dim, eps=1e-8, **kw)
        self.out = ops.Linear(dim, dim, **kw)
        self.attn_scale = nn.Parameter(torch.empty(dim, **kw))
        self.norm2 = ops.RMSNorm(dim, eps=1e-6, **kw)
        self.up = ops.Linear(dim, hidden * 2, bias=False, **kw)  # gate and value, fused from w1 and w3
        self.down = ops.Linear(hidden, dim, **kw)
        self.mlp_scale = nn.Parameter(torch.empty(dim, **kw))

    def forward(self, x, attention):
        # q and k are normalized over all heads together, not per head.
        q, k, v = linear_input_act(self.qkv, x, "rms_norm", self.norm1, 1e-6).chunk(3, -1)
        h = attention(self.q_norm(q), self.k_norm(k), v, self.heads)
        x = linear_input_act(self.out, h, None, residual=x, residual_scale=cast_to_input(self.attn_scale, x))
        h = linear_input_act(self.up, x, "rms_norm", self.norm2, 1e-6)
        return linear_input_act(self.down, h, "swiglu", residual=x, residual_scale=cast_to_input(self.mlp_scale, x))


class FlowTransformer(nn.Module):
    def __init__(self, ops, dim=1536, depth=30, heads=24, hidden=3072, cond_dim=5120, latents=NUM_LATENTS, **kw):
        super().__init__()
        self.cond_in = ops.Linear(cond_dim, dim, **kw)
        self.cond_out = ops.Linear(dim, dim, **kw)
        self.latent_in = ops.Linear(LATENT_DIM, dim, **kw)
        self.pos_embed = nn.Parameter(torch.empty(1, latents, dim, **kw))
        self.time_tokens = nn.Parameter(torch.empty(1, 96, dim, **kw))
        self.blocks = nn.ModuleList(FlowBlock(dim, heads, hidden, ops, **kw) for _ in range(depth))
        self.norm_out = ops.RMSNorm(dim, eps=1e-6, **kw)
        self.latent_out = ops.Linear(dim, LATENT_DIM, **kw)

    def embed_image(self, tokens):
        return self.cond_out(F.gelu(self.cond_in(tokens), approximate="tanh"))

    def forward(self, noise, cond, attention, progress=None):
        z = self.latent_in(noise.to(cond.dtype))
        x = torch.cat((z + cast_to_input(self.pos_embed, z), cond, cast_to_input(self.time_tokens, z)), 1)
        prefetch = comfy.model_prefetch
        queue = prefetch.make_prefetch_queue(list(self.blocks), x.device, {"prefetch_dynamic_vbars": True})
        try:
            for block in self.blocks:
                prefetch.prefetch_queue_pop(queue, x.device, block, x.dtype)
                x = block(x, attention)
                if progress is not None:
                    progress()
            prefetch.prefetch_queue_pop(queue, x.device, None)
        finally:  # also when the user cancels between two blocks
            prefetch.cleanup_prefetch_queues()
        velocity = self.latent_out(self.norm_out(x[:, :noise.shape[1]])).float()
        return (noise + velocity) * LATENT_STD + LATENT_MEAN


# ---------------------------------------------------------------- perceiver decoders


class MLP(nn.Module):
    def __init__(self, dim, act, ops, **kw):
        super().__init__()
        self.act = act
        gated = act == "swiglu"
        self.up = ops.Linear(dim, dim * (8 if gated else 4), bias=not gated, **kw)
        self.down = ops.Linear(dim * 4, dim, bias=not gated, **kw)

    def forward(self, x):
        return linear_input_act(self.down, self.up(x), self.act)


class SelfAttention(nn.Module):
    def __init__(self, dim, inner, heads, ops, **kw):
        super().__init__()
        self.heads = heads
        self.qkv = ops.Linear(dim, inner * 3, **kw)
        self.q_norm = ops.RMSNorm(inner, eps=1e-8, **kw)
        self.k_norm = ops.RMSNorm(inner, eps=1e-8, **kw)
        self.out = ops.Linear(inner, dim, **kw)

    def forward(self, x, attention):
        q, k, v = self.qkv(x).chunk(3, -1)
        return self.out(attention(self.q_norm(q), self.k_norm(k), v, self.heads))


class CrossAttention(nn.Module):
    def __init__(self, dim, inner, heads, context_dim, ops, **kw):
        super().__init__()
        self.heads = heads
        self.norm_x = ops.LayerNorm(dim, eps=1e-5, **kw)
        self.norm_context = ops.LayerNorm(context_dim, eps=1e-5, **kw)
        self.q = ops.Linear(dim, inner, **kw)
        self.kv = ops.Linear(context_dim, inner * 2, **kw)
        self.q_norm = ops.RMSNorm(inner, eps=1e-8, **kw)
        self.k_norm = ops.RMSNorm(inner, eps=1e-8, **kw)
        self.out = ops.Linear(inner, dim, **kw)

    def forward(self, x, context, attention):
        k, v = self.kv(self.norm_context(context)).chunk(2, -1)
        q = self.q(self.norm_x(x))
        return self.out(attention(self.q_norm(q), self.k_norm(k), v, self.heads))


class PerceiverBlock(nn.Module):
    """Queries read the latent tokens, then attend to each other twice."""

    def __init__(self, dim, inner, context_dim, act, context_proj, ops, heads=8, **kw):
        super().__init__()
        self.context_proj = ops.Linear(context_dim, context_dim, bias=False, **kw) if context_proj else nn.Identity()
        self.cross = CrossAttention(dim, inner, heads, context_dim, ops, **kw)
        self.cross_norm = ops.LayerNorm(dim, eps=1e-6, **kw)
        self.cross_mlp = MLP(dim, act, ops, **kw)
        self.norm1 = nn.ModuleList(ops.LayerNorm(dim, eps=1e-6, **kw) for _ in range(2))
        self.attn = nn.ModuleList(SelfAttention(dim, inner, heads, ops, **kw) for _ in range(2))
        self.norm2 = nn.ModuleList(ops.LayerNorm(dim, eps=1e-6, **kw) for _ in range(2))
        self.mlp = nn.ModuleList(MLP(dim, act, ops, **kw) for _ in range(2))

    def forward(self, x, latent, attention, self_attention):
        x = x + self.cross(x, self.context_proj(latent), attention)
        x = x + self.cross_mlp(self.cross_norm(x))
        for i in range(2):
            x = x + self.attn[i](self.norm1[i](x), self_attention[i])
            x = x + self.mlp[i](self.norm2[i](x))
        return x


class VoxelDecoder(nn.Module):
    def __init__(self, ops, dim=512, depth=4, **kw):
        super().__init__()
        self.latent_in = ops.Linear(LATENT_DIM, dim, **kw)
        self.queries = nn.Parameter(torch.empty(1, 16 ** 3, dim, **kw))
        self.blocks = nn.ModuleList(PerceiverBlock(dim, dim * 2, dim, "gelu_tanh", False, ops, **kw) for _ in range(depth))
        self.norm_out = ops.LayerNorm(dim, eps=1e-6, **kw)
        self.out = ops.Linear(dim, 8, **kw)

    def forward(self, latent, attention):
        context = self.latent_in(latent)
        x = cast_to_input(self.queries, context)
        for block in self.blocks:
            x = block(x, context, attention, (attention, attention))
        return self.out(self.norm_out(x)).transpose(1, 2).reshape(1, 8, 16, 16, 16)


class ChannelNorm(nn.Module):
    def __init__(self, dim, ops, **kw):
        super().__init__()
        self.norm = ops.LayerNorm(dim, eps=1e-5, **kw)

    def forward(self, x):
        return F.silu(self.norm(x.movedim(1, -1)), inplace=True).movedim(-1, 1)


class ResBlock3d(nn.Module):
    def __init__(self, dim, ops, **kw):
        super().__init__()
        self.norm1 = ChannelNorm(dim, ops, **kw)
        self.conv1 = ops.Conv3d(dim, dim, 3, padding=1, **kw)
        self.norm2 = ChannelNorm(dim, ops, **kw)
        self.conv2 = ops.Conv3d(dim, dim, 3, padding=1, **kw)

    def forward(self, x):
        return x + self.conv2(self.norm2(self.conv1(self.norm1(x))))


class Upsample3d(nn.Module):
    def __init__(self, dim, out, ops, **kw):
        super().__init__()
        self.conv = ops.Conv3d(dim, out * 8, 3, padding=1, **kw)

    def forward(self, x):
        n = x.shape[-1]
        x = self.conv(x).reshape(1, -1, 2, 2, 2, n, n, n).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(1, -1, n * 2, n * 2, n * 2).contiguous(memory_format=torch.channels_last_3d)


class OccupancyDecoder(nn.Module):
    """TRELLIS sparse-structure decoder: a 16^3 x 8 latent to 64^3 occupancy logits."""

    def __init__(self, ops, dims=(512, 128, 32), **kw):
        super().__init__()
        self.conv_in = ops.Conv3d(8, dims[0], 3, padding=1, **kw)
        blocks = [ResBlock3d(dims[0], ops, **kw) for _ in range(2)]
        for i, dim in enumerate(dims):
            blocks += [ResBlock3d(dim, ops, **kw) for _ in range(2)]
            if i + 1 < len(dims):
                blocks.append(Upsample3d(dim, dims[i + 1], ops, **kw))
        self.blocks = nn.ModuleList(blocks)
        self.norm_out = ChannelNorm(dims[-1], ops, **kw)
        self.conv_out = ops.Conv3d(dims[-1], 1, 3, padding=1, **kw)

    def forward(self, x):
        x = self.conv_in(x.contiguous(memory_format=torch.channels_last_3d))
        for block in self.blocks:
            x = block(x)
        return self.conv_out(self.norm_out(x))[0, 0]


def window_groups(voxels, shift):
    """Windows of 8^3 voxels as padded gather indices, bucketed by power-of-two length.

    Integer arithmetic on the CPU, so no window depends on rounding and the GPU never has to synchronize.
    Returns [(indices (W, L), key mask (W, 1, 1, L))] and, for each voxel, its slot in the flattened outputs.
    """
    ids = torch.div(voxels + shift, 8, rounding_mode="floor") @ torch.tensor([256, 16, 1])
    order = torch.argsort(ids, stable=True)
    lengths = torch.unique_consecutive(ids[order], return_counts=True)[1]
    starts = torch.cumsum(lengths, 0) - lengths
    widths = 2 ** torch.ceil(torch.log2(lengths.double())).long()
    groups, slot, base = [], torch.empty_like(order), 0
    for width in torch.unique(widths).tolist():
        pick = widths == width
        valid = torch.arange(width) < lengths[pick, None]
        index = order[starts[pick, None] + torch.arange(width) * valid]
        slot[index[valid]] = base + valid.flatten().nonzero()[:, 0]
        groups.append((index, valid[:, None, None]))
        base += index.numel()
    return groups, slot


class WindowAttention:
    """Self-attention inside each window. Every voxel is read and written by one gather."""

    def __init__(self, voxels, shift, device):
        groups, slot = window_groups(voxels, shift)
        self.groups = [(index.to(device), mask.to(device)) for index, mask in groups]
        self.slot = slot.to(device)

    def __call__(self, q, k, v, heads):
        out = [sdpa(q[0, i], k[0, i], v[0, i], heads, mask).flatten(0, 1) for i, mask in self.groups]
        return torch.cat(out)[self.slot][None]


class OutputHead(nn.Module):
    def __init__(self, dim, out, ops, **kw):
        super().__init__()
        self.norm_in = ops.LayerNorm(dim, eps=1e-6, **kw)
        self.up = ops.Linear(dim, dim * 2, bias=False, **kw)
        self.down = ops.Linear(dim, dim, bias=False, **kw)
        self.norm_out = ops.LayerNorm(dim, eps=1e-6, **kw)
        self.out = ops.Linear(dim, out, **kw)

    def forward(self, x):
        x = linear_input_act(self.down, self.up(self.norm_in(x)), "swiglu")
        return self.out(self.norm_out(x))


class GaussianDecoder(nn.Module):
    def __init__(self, ops, dim=512, depth=6, **kw):
        super().__init__()
        self.point_in = ops.Linear(3 + 2 * 3 * 32, dim, **kw)
        self.point_head = OutputHead(dim, dim, ops, **kw)
        self.blocks = nn.ModuleList(PerceiverBlock(dim, dim, LATENT_DIM, "swiglu", True, ops, **kw) for _ in range(depth))
        self.shape_head = OutputHead(dim, GAUSSIANS_PER_VOXEL * 10, ops, **kw)
        self.color_head = OutputHead(dim, GAUSSIANS_PER_VOXEL * 49, ops, **kw)

    def forward(self, latent, voxels, attention):
        """voxels: (N, 3) integer cells on the CPU. Returns the per-voxel features and voxel centers."""
        centers = ((voxels.float() + 0.5) / 32 - 1).to(latent.device)
        x = self.point_head(self.point_in(fourier(centers, 12.0, 32).to(latent.dtype)))[None]
        windows = tuple(WindowAttention(voxels, shift, latent.device) for shift in (0, 4))
        for block in self.blocks:
            x = block(x, latent, attention, windows)
        return x[0], centers

    def activate(self, x, centers):
        """Heads and activations for a slice of voxels, in FP32."""
        offset, rotation, scale = self.shape_head(x).float().view(-1, GAUSSIANS_PER_VOXEL, 10).split((3, 4, 3), -1)
        color = self.color_head(x).float().view(-1, 49)
        return (
            (centers[:, None] + (offset.sigmoid() * 2 - 1) * 0.05).reshape(-1, 3),
            ((scale.sigmoid() * 0.01).square() + 1e-6).sqrt().reshape(-1, 3),
            F.normalize(rotation, dim=-1).reshape(-1, 4),
            (color[:, :1] + 0.1).sigmoid(),
            color[:, 1:].reshape(-1, 16, 3),
        )


class FLiTo(nn.Module):
    def __init__(self, dtype=None, device=None, operations=comfy.ops.manual_cast, conv_dtype=None):
        super().__init__()
        kw = {"dtype": dtype, "device": device}
        self.image = ImageEncoder(operations, **kw)
        self.flow = FlowTransformer(operations, **kw)
        self.voxel = VoxelDecoder(operations, **kw)
        self.occupancy = OccupancyDecoder(operations, dtype=conv_dtype or dtype, device=device)
        self.gaussian = GaussianDecoder(operations, **kw)

    def encode_image(self, rgb, alpha, dtype):
        """(1, 3, 518, 518) premultiplied RGB and (1, 1, 518, 518) alpha to 1374 conditioning tokens."""
        return self.flow.embed_image(self.image(rgb, alpha, dtype))

    def occupied_voxels(self, latent, dtype, attention, conv_dtype):
        logits = self.occupancy(self.voxel(latent.to(dtype), attention).to(conv_dtype))
        return (logits.permute(2, 1, 0) >= 0).nonzero().cpu()
