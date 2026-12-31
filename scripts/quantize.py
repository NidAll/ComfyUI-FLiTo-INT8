"""Build one ComfyUI checkpoint for FLiTo from the three upstream files.

    python scripts/quantize.py --flito flito_1step.ckpt --dino model.safetensors \
        --occupancy ss_dec_conv3d_16l8_fp16.safetensors --format int8 --output flito_1step_int8_convrot.safetensors

Formats: int8 (INT8 ConvRot-256 on the image encoder, flow transformer and Gaussian decoder), bf16, fp32.
Reads tensors only: the pickle checkpoint is opened with weights_only=True.
"""

import argparse
import hashlib
import json
import re

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

GROUP = 256
# Projections at the model boundary, the voxel decoder and the output heads stay in 16 bit: they are
# cheap to run, and occupancy is a hard threshold that turns small errors into missing voxels.
QUANTIZE = {
    "flow": r"flow\.blocks\.\d+\.(qkv|out|up|down)\.weight",
    "image": r"image\.blocks\.\d+\.(qkv|out|fc1|fc2)\.weight",
    "gaussian": r"gaussian\.blocks\.\d+\.(cross\.(q|out)|cross_mlp\.(up|down)|attn\.\d\.(qkv|out)|mlp\.\d\.(up|down))\.weight",
}
VARIANT = {"int8": ("flow", "image", "gaussian"), "bf16": (), "fp32": ()}

PERCEIVER = [
    (r"kv_linear", "context_proj"), (r"ca_ln", "cross_norm"), (r"ca_mlp", "cross_mlp"), (r"ca_layer", "cross"),
    (r"ln1_layers", "norm1"), (r"ln2_layers", "norm2"), (r"sa_layers", "attn"), (r"mlp_layers", "mlp"),
    (r"linear_(q|kv|qkv|out)", r"\1"), (r"rmsnorm_([qk])\.scale", r"\1_norm.weight"),
    (r"layernorm_q", "norm_x"), (r"layernorm_kv", "norm_context"),
    (r"(fc1|w12)", "up"), (r"(fc2|w3)", "down"),
]
HEAD = [(r"\.0\.", ".norm_in."), (r"\.1\.w12", ".up"), (r"\.1\.w3", ".down"), (r"\.2\.norm_final", ".norm_out"),
        (r"\.2\.linear", ".out")]


def rename(name, rules):
    for pattern, new in rules:
        name = re.sub(pattern, new, name)
    return name


def take(sd, prefix):
    return {k[len(prefix):]: v.float() for k, v in sd.items() if k.startswith(prefix)}


def fourier(pos, freqs):
    phase = (pos[..., None] * freqs).flatten(-2)
    return torch.cat((pos, phase.sin(), phase.cos()), -1)


def image_encoder(dino, patch):
    out = {
        "prefix": torch.cat((dino["cls_token"], dino["reg_token"]), 1),
        "pos_embed": dino["pos_embed"],
        "patch_embed.weight": dino["patch_embed.proj.weight"], "patch_embed.bias": dino["patch_embed.proj.bias"],
        "rgba_prefix": patch["learnable_paddings"][None],
        "rgba_embed.weight": patch["learnable_model.weight"], "rgba_embed.bias": patch["learnable_model.bias"],
    }
    names = [(r"attn\.qkv", "qkv"), (r"attn\.proj", "out"), (r"mlp\.", ""), (r"ls1\.gamma", "attn_scale"), (r"ls2\.gamma", "mlp_scale")]
    out.update({rename(k, names): v for k, v in dino.items() if k.startswith("blocks.")})
    return out


def flow_transformer(sd):
    """Evaluate the three time embeddings at t = 0, 1, 1, the only values a one-step sampler uses."""
    times = []
    for name, t in (("start", 0.0), ("end", 1.0), ("delta", 1.0)):
        p = f"time_embedder_dict.time_{name}."
        angle = sd[p + "freqs"] * t
        h = F.linear(torch.cat((angle.cos(), angle.sin())), sd[p + "mlp.0.weight"], sd[p + "mlp.0.bias"])
        times.append(F.linear(F.silu(h), sd[p + "mlp.2.weight"], sd[p + "mlp.2.bias"]).expand(32, -1))
    out = {
        "time_tokens": (torch.cat(times) + sd["cond_pos_mtx"])[None],
        "pos_embed": sd["pos_mtx"][None],
        "norm_out.weight": sd["modality_final_layers.0.norm.scale"],
    }
    for new, old in (("cond_in", "cond_embedder.y_proj.fc1"), ("cond_out", "cond_embedder.y_proj.fc2"),
                     ("latent_in", "z_proj"), ("latent_out", "modality_final_layers.0.linear")):
        out[new + ".weight"], out[new + ".bias"] = sd[old + ".weight"], sd[old + ".bias"]
    names = [(r"shared_blocks", "blocks"), (r"attn\.linear_", ""), (r"attn\.rmsnorm_([qk])\.scale", r"\1_norm.weight"),
             (r"(norm[12])\.scale", r"\1.weight"), (r"mlp\.w2", "down")]
    for k, v in sd.items():
        if k.startswith("shared_blocks.") and not re.search(r"mlp\.w[13]\.", k):
            out[rename(k, names)] = v
        elif k.endswith("mlp.w1.weight"):  # silu(w1 x) * (w3 x): one projection with the gate first
            out[k.replace("shared_blocks", "blocks").replace("mlp.w1", "up")] = torch.cat((v, sd[k.replace("w1", "w3")]))
    return out


def voxel_decoder(sd):
    axis = (torch.arange(16) + 0.5) / 8 - 1
    grid = fourier(torch.cartesian_prod(axis, axis, axis), sd["net.zyx_pos_encoder.freq_bands"])
    linear = "net.init_query_linear."
    out = {"queries": (sd["net.init_query"].reshape(4096, 512) + F.linear(grid, sd[linear + "weight"], sd[linear + "bias"]))[None]}
    names = [(r"^input_linear", "latent_in"), (r"^final_layer\.norm_final", "norm_out"), (r"^final_layer\.linear", "out"),
             (r"^net\.encoder\.", "")] + PERCEIVER
    out.update({rename(k, names): v for k, v in sd.items() if not re.match(r"net\.(init_query|zyx)", k)})
    return out


def occupancy_decoder(sd):
    def name(k):
        k = re.sub(r"^middle_block\.(\d+)", lambda m: "blocks." + m[1], k) if k.startswith("middle_block") else \
            re.sub(r"^blocks\.(\d+)", lambda m: f"blocks.{int(m[1]) + 2}", k)
        k = re.sub(r"^input_layer", "conv_in", re.sub(r"^out_layer\.0", "norm_out.norm", re.sub(r"^out_layer\.2", "conv_out", k)))
        return re.sub(r"\.(norm[12])\.", r".\1.norm.", k)
    return {name(k): v for k, v in sd.items()}


def gaussian_decoder(sd):
    expected = 2.0 ** torch.linspace(0, 12, 32)
    if not torch.allclose(sd["xyz_encoding.freq_bands"], expected, rtol=1e-6):
        raise ValueError("unexpected point encoding frequencies")
    out = {}
    for k, v in sd.items():
        if k.startswith("perceiver."):
            out[rename(k[len("perceiver."):], PERCEIVER)] = v
        elif k.startswith("point_linear"):
            out[k.replace("point_linear", "point_in")] = v
        elif not k.startswith("xyz_encoding"):
            k = k.replace("point_mlp", "point_head").replace("gs_output_shape_mlp", "shape_head").replace("gs_output_color_mlp", "color_head")
            out[rename(k, HEAD)] = v
    return out


def unify(flito, dino, occupancy):
    state = torch.load(flito, map_location="cpu", mmap=True, weights_only=True)["state_dict"]
    parts = {
        "image": image_encoder(take(load_file(dino), ""), take(state, "patch_encoder.")),
        "flow": flow_transformer(take(state, "velocity_estimator_ema.module.")),
        "voxel": voxel_decoder(take(state, "pretrained_tokenizer.voxel_decoder.")),
        "occupancy": occupancy_decoder(take(load_file(occupancy), "")),
        "gaussian": gaussian_decoder(take(state, "pretrained_tokenizer.gs_decoder.")),
    }
    return {f"{part}.{k}": v for part, tensors in parts.items() for k, v in tensors.items()}




def quantize(weight, steps=24):
    """Rotated INT8 rows. Each row keeps the clipping scale with the lowest squared error, absmax included."""
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight

    rotated = rotate_int8_convrot_weight(weight, GROUP)
    absmax = rotated.abs().amax(1, keepdim=True).clamp_min(1e-30) / 127
    best, error = absmax, torch.full_like(absmax, torch.inf)
    for ratio in torch.linspace(1.0, 0.6, steps).tolist():
        scale = absmax * ratio
        e = ((rotated / scale).round().clamp(-127, 127) * scale - rotated).square().sum(1, keepdim=True)
        best, error = torch.where(e < error, scale, best), torch.minimum(e, error)
    return (rotated / best).round().clamp(-127, 127).to(torch.int8), best, (error.sum() / rotated.square().sum()).item()


def convert(state, variant, parts=None):
    parts = VARIANT[variant] if parts is None else parts
    dtype = torch.float32 if variant == "fp32" else torch.bfloat16
    selected = re.compile("|".join(QUANTIZE[p] for p in parts) or r"$^")
    out, layers, errors = {}, {}, {}
    for k, v in state.items():
        if selected.fullmatch(k):
            layer = k[:-len(".weight")]
            out[k], out[layer + ".weight_scale"], errors[layer] = quantize(v)
            layers[layer] = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP}
        elif k.startswith("occupancy.") and variant != "fp32":
            out[k] = v.half()  # published in FP16, and FP16 is what the conv3d kernels want
        else:
            out[k] = v.to(dtype)
    return {k: v.contiguous().clone() for k, v in out.items()}, layers, errors


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("flito", "dino", "occupancy", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--format", choices=VARIANT, default="int8")
    args = p.parse_args()
    out, layers, errors = convert(unify(args.flito, args.dino, args.occupancy), args.format)
    metadata = {
        "format": "pt",
        "flito_config": json.dumps({"version": 1, "steps": 1, "sources": {n: sha256(getattr(args, n)) for n in ("flito", "dino", "occupancy")}}),
        "license": "Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.",
        "modifications": "Model Derivative of apple/FLiTo: unified with DINOv2 and the TRELLIS occupancy decoder, constants folded, "
                         f"stored as {args.format}.",
    }
    if layers:
        metadata["_quantization_metadata"] = json.dumps({"format_version": "1.0", "layers": layers})
        worst = max(errors, key=errors.get)
        print(f"{len(layers)} INT8 layers, relative weight error mean {sum(errors.values()) / len(errors):.2e}, worst {errors[worst]:.2e} ({worst})")
    save_file(out, args.output, metadata=metadata)
    print(f"{args.output}: {len(out)} tensors, {sum(v.nbytes for v in out.values()) / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
