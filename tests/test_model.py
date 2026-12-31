import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import comfy.ops
from flito import model as M
import quantize as Q


def test_windows_equal_dense_masked_attention():
    voxels = torch.unique(torch.randint(0, 64, (700, 3)), dim=0)
    q, k, v = torch.randn(3, 1, len(voxels), 64).unbind(0)
    centers = (voxels + 0.5) / 32 - 1
    for shift, offset in ((0, 0.0), (4, 0.5)):
        cells = torch.floor(centers * 4 + offset)
        same = (cells[:, None] == cells[None]).all(-1)
        assert torch.allclose(M.WindowAttention(voxels, shift, "cpu")(q, k, v, 8), M.sdpa(q, k, v, 8, same[None, None]), atol=1e-5)


def tiny_flow(ops, dtype):
    return M.FlowTransformer(ops, dim=256, depth=2, heads=4, hidden=512, cond_dim=64, latents=40, dtype=dtype)


def upstream_state(dim=256, hidden=512, cond=64, latents=40, depth=2):
    r = torch.randn
    sd = {"pos_mtx": r(latents, dim), "cond_pos_mtx": r(96, dim), "z_proj.weight": r(dim, 32) / 6, "z_proj.bias": r(dim),
          "cond_embedder.y_embedding": r(cond), "cond_embedder.y_proj.fc1.weight": r(dim, cond) / 8, "cond_embedder.y_proj.fc1.bias": r(dim),
          "cond_embedder.y_proj.fc2.weight": r(dim, dim) / 16, "cond_embedder.y_proj.fc2.bias": r(dim),
          "modality_final_layers.0.norm.scale": r(dim), "modality_final_layers.0.linear.weight": r(32, dim) / 16, "modality_final_layers.0.linear.bias": r(32)}
    for t in ("start", "end", "delta"):
        p = f"time_embedder_dict.time_{t}."
        sd |= {p + "freqs": r(128).abs(), p + "mlp.0.weight": r(dim, 256) / 16, p + "mlp.0.bias": r(dim), p + "mlp.2.weight": r(dim, dim) / 16, p + "mlp.2.bias": r(dim)}
    for i in range(depth):
        p = f"shared_blocks.{i}."
        sd |= {p + n: r(dim) for n in ("attn_scale", "mlp_scale", "attn.rmsnorm_q.scale", "attn.rmsnorm_k.scale", "norm1.scale", "norm2.scale", "attn.linear_out.bias", "mlp.w2.bias")}
        sd |= {p + "attn.linear_qkv.weight": r(dim * 3, dim) / 16, p + "attn.linear_qkv.bias": r(dim * 3), p + "attn.linear_out.weight": r(dim, dim) / 16,
               p + "mlp.w1.weight": r(hidden, dim) / 16, p + "mlp.w3.weight": r(hidden, dim) / 16, p + "mlp.w2.weight": r(dim, hidden) / 23}
    return sd


def upstream_forward(sd, noise, tokens, heads=4):
    """The published equations, written out plainly from the unconverted tensors."""
    def lin(n, x):
        return F.linear(x, sd[n + ".weight"], sd.get(n + ".bias"))

    def rms(n, x, eps):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * sd[n + ".scale"]

    time = []
    for name, t in (("start", 0), ("end", 1), ("delta", 1)):
        p = f"time_embedder_dict.time_{name}."
        a = sd[p + "freqs"] * t
        time.append(lin(p + "mlp.2", F.silu(lin(p + "mlp.0", torch.cat((a.cos(), a.sin()))))).expand(32, -1))
    cond = lin("cond_embedder.y_proj.fc2", F.gelu(lin("cond_embedder.y_proj.fc1", tokens), approximate="tanh"))
    x = torch.cat((lin("z_proj", noise) + sd["pos_mtx"], cond, (torch.cat(time) + sd["cond_pos_mtx"])[None]), 1)
    for i in range(2):
        p = f"shared_blocks.{i}."
        q, k, v = lin(p + "attn.linear_qkv", rms(p + "norm1", x, 1e-6)).chunk(3, -1)
        q, k, v = (t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in (rms(p + "attn.rmsnorm_q", q, 1e-8), rms(p + "attn.rmsnorm_k", k, 1e-8), v))
        h = ((q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5).softmax(-1) @ v
        x = x + sd[p + "attn_scale"] * lin(p + "attn.linear_out", h.transpose(1, 2).flatten(2))
        y = rms(p + "norm2", x, 1e-6)
        x = x + sd[p + "mlp_scale"] * lin(p + "mlp.w2", F.silu(lin(p + "mlp.w1", y)) * lin(p + "mlp.w3", y))
    velocity = lin("modality_final_layers.0.linear", rms("modality_final_layers.0.norm", x[:, :noise.shape[1]], 1e-6))
    return (noise + velocity) * 1.6464 + 0.0661


@pytest.mark.parametrize("variant,limit", [("fp32", 1e-4), ("int8", 0.03)])
def test_converted_flow_matches_the_published_equations(variant, limit):
    sd = upstream_state()
    noise, tokens = torch.randn(1, 40, 32), torch.randn(1, 20, 64)
    state, layers, _ = Q.convert({"flow." + k: v for k, v in Q.flow_transformer(sd).items()}, variant, ("flow",) if variant == "int8" else ())
    assert len(layers) == (8 if variant == "int8" else 0)
    dtype = torch.float32 if variant == "fp32" else torch.bfloat16
    state, _ = comfy.utils.convert_old_quants(state, "", {"_quantization_metadata": json.dumps({"layers": layers})})
    flow = tiny_flow(comfy.ops.mixed_precision_ops({"mixed_ops": True}, dtype), dtype)
    flow.load_state_dict({k[5:]: v for k, v in state.items()}, strict=True)
    out = flow(noise, flow.embed_image(tokens.to(dtype)), M.sdpa)
    expected = upstream_forward(sd, noise, tokens)
    assert ((out - expected).norm() / expected.norm()).item() < limit


def test_quantizer_never_does_worse_than_absmax():
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight, quantize_int8_convrot_weight
    w = torch.randn(64, 512) * torch.rand(64, 1)
    q, scale, error = Q.quantize(w)
    ours, plain = ((dequantize_int8_convrot_weight(*t, 256) - w).square().sum() for t in ((q, scale), quantize_int8_convrot_weight(w, 256)))
    assert ours <= plain and error < 1e-3


def test_wrong_checkpoint_is_rejected_from_its_header(tmp_path):
    from flito.runtime import check_file
    save_file({"flow.time_tokens": torch.zeros(1)}, tmp_path / "x.safetensors")
    with pytest.raises(ValueError, match="quantize.py"):
        check_file(str(tmp_path / "x.safetensors"))


def test_ram_cache_protects_the_loaded_model():
    from types import SimpleNamespace
    from comfy_execution.caching import all_outputs_dynamic
    from flito.runtime import FLiToModel
    model = FLiToModel.__new__(FLiToModel)
    model.patcher = SimpleNamespace(is_dynamic=lambda: True)
    assert all_outputs_dynamic([[model]])


def test_benchmark_reads_comfyui_history(monkeypatch):
    import benchmark
    status = {"status_str": "success", "messages": [["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 3500}]]}
    monkeypatch.setattr(benchmark, "call", lambda url, body=None: {"prompt_id": "a"} if body else {"a": {"status": status}})
    assert benchmark.run("http://x", {}) == 2.5


def test_model_is_prepared_again_only_after_another_model_ran(monkeypatch):
    from types import SimpleNamespace
    from flito import runtime
    calls = []
    model = runtime.FLiToModel.__new__(runtime.FLiToModel)
    model.patcher = SimpleNamespace(is_dynamic=lambda: True)
    model.device, pins = "gpu", {"active": False, "failed": True}
    model.model = SimpleNamespace(dynamic_pins={"gpu": pins})
    ours, other = SimpleNamespace(model=model.patcher, currently_used=False), SimpleNamespace(model=object())
    monkeypatch.setattr(runtime.mm, "load_models_gpu", lambda *a, **k: calls.append(1))
    for loaded, expected in (([], 1), ([ours, other], 1), ([other, ours], 2)):
        monkeypatch.setattr(runtime.mm, "current_loaded_models", loaded)
        model.load()
        assert len(calls) == expected
    assert pins == {"active": True, "failed": False}  # protected from RAM eviction, exactly as after a full load
    model.patcher.is_dynamic = lambda: False  # without DynamicVRAM ComfyUI has to make room every time
    monkeypatch.setattr(runtime.mm, "current_loaded_models", [ours])
    model.load()
    assert len(calls) == 3


@pytest.mark.parametrize("min_opacity", [0.0, 0.5])
def test_decode_collects_every_slice_in_order(monkeypatch, min_opacity):
    from types import SimpleNamespace
    from flito import runtime
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decoder = M.GaussianDecoder(comfy.ops.manual_cast, depth=1, dtype=torch.float32)
    for p in decoder.parameters():
        p.copy_(torch.randn(p.shape) / (p.shape[-1] ** 0.5 if p.ndim == 2 else 1))
    decoder.to(device)
    voxels = torch.unique(torch.randint(0, 64, (70, 3)), dim=0)
    model = runtime.FLiToModel.__new__(runtime.FLiToModel)
    model.model = SimpleNamespace(occupied_voxels=lambda *a: voxels, gaussian=decoder)
    model.dtype, model.attention, model.conv_dtype = torch.float32, M.sdpa, torch.float32
    latent = torch.randn(1, 50, 32, device=device)
    monkeypatch.setattr(runtime, "HEAD_CHUNK", 32)
    out = model.decode(latent, 2, min_opacity)
    whole = runtime.to_splat_frame(*decoder.activate(*decoder(latent, voxels, M.sdpa)), 2)
    keep = whole[3][:, 0] >= min_opacity
    assert [t.shape[1:] for t in out] == [(3,), (3,), (4,), (1,), (9, 3)] and 0 < len(out[0]) <= len(voxels) * 64
    for a, b in zip(out, whole):
        assert a.device.type == "cpu" and torch.allclose(a, b[keep].cpu(), atol=1e-4)
