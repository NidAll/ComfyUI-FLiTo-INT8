"""Every converted stage against its published equations, written out from the unconverted tensor names."""
import torch
import torch.nn.functional as F

import comfy.ops
from flito import model as M
import quantize as Q

OPS = comfy.ops.manual_cast
r = torch.randn


def close(a, b, limit=1e-4):
    assert a.shape == b.shape and ((a - b).norm() / b.norm()).item() < limit


def linear(sd, n, x):
    return F.linear(x, sd[n + ".weight"], sd.get(n + ".bias"))


def layer(sd, n, x, eps):
    return F.layer_norm(x, x.shape[-1:], sd[n + ".weight"], sd[n + ".bias"], eps)


def rms(sd, n, x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-8) * sd[n + ".scale"]


def attend(q, k, v, heads, same=None):
    q, k, v = (t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in (q, k, v))
    a = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
    return ((a if same is None else a.masked_fill(~same, -torch.inf)).softmax(-1) @ v).transpose(1, 2).flatten(2)


def weights(shapes):
    return {k: r(s) / (s[-1] ** 0.5 if len(s) == 2 else 1) for k, s in shapes.items()}


def perceiver(prefix, dim, inner, ctx, gated, kv_linear):
    up, down = ("w12", "w3") if gated else ("fc1", "fc2")
    s = {}
    if kv_linear:
        s["kv_linear.weight"] = (ctx, ctx)

    def lin(n, o, i, bias=True):
        s[n + ".weight"] = (o, i)
        if bias:
            s[n + ".bias"] = (o,)

    def ln(n, d):
        s[n + ".weight"] = s[n + ".bias"] = (d,)

    def mlp(n):
        lin(f"{n}.{up}", dim * (8 if gated else 4), dim, not gated)
        lin(f"{n}.{down}", dim, dim * 4, not gated)

    ln("ca_ln", dim); ln("ca_layer.layernorm_q", dim); ln("ca_layer.layernorm_kv", ctx); mlp("ca_mlp")
    lin("ca_layer.linear_q", inner, dim); lin("ca_layer.linear_kv", inner * 2, ctx); lin("ca_layer.linear_out", dim, inner)
    s["ca_layer.rmsnorm_q.scale"] = s["ca_layer.rmsnorm_k.scale"] = (inner,)
    for i in range(2):
        ln(f"ln1_layers.{i}", dim); ln(f"ln2_layers.{i}", dim); mlp(f"mlp_layers.{i}")
        lin(f"sa_layers.{i}.linear_qkv", inner * 3, dim); lin(f"sa_layers.{i}.linear_out", dim, inner)
        s[f"sa_layers.{i}.rmsnorm_q.scale"] = s[f"sa_layers.{i}.rmsnorm_k.scale"] = (inner,)
    return {prefix + k: v for k, v in s.items()}


def perceiver_forward(sd, p, x, latent, gated, same=(None, None)):
    def mlp(n, x):
        if gated:
            a, b = linear(sd, p + n + ".w12", x).chunk(2, -1)
            return linear(sd, p + n + ".w3", F.silu(a) * b)
        return linear(sd, p + n + ".fc2", F.gelu(linear(sd, p + n + ".fc1", x), approximate="tanh"))

    ctx = linear(sd, p + "kv_linear", latent) if p + "kv_linear.weight" in sd else latent
    c = p + "ca_layer."
    k, v = linear(sd, c + "linear_kv", layer(sd, c + "layernorm_kv", ctx, 1e-5)).chunk(2, -1)
    q = linear(sd, c + "linear_q", layer(sd, c + "layernorm_q", x, 1e-5))
    x = x + linear(sd, c + "linear_out", attend(rms(sd, c + "rmsnorm_q", q), rms(sd, c + "rmsnorm_k", k), v, 8))
    x = x + mlp("ca_mlp", layer(sd, p + "ca_ln", x, 1e-6))
    for i in range(2):
        s = f"{p}sa_layers.{i}."
        q, k, v = linear(sd, s + "linear_qkv", layer(sd, f"{p}ln1_layers.{i}", x, 1e-6)).chunk(3, -1)
        x = x + linear(sd, s + "linear_out", attend(rms(sd, s + "rmsnorm_q", q), rms(sd, s + "rmsnorm_k", k), v, 8, same[i]))
        x = x + mlp(f"mlp_layers.{i}", layer(sd, f"{p}ln2_layers.{i}", x, 1e-6))
    return x


def test_image_encoder():
    d = 32
    s = {"cls_token": (1, 1, d), "reg_token": (1, 4, d), "pos_embed": (1, 9, d), "patch_embed.proj.weight": (d, 3, 14, 14), "patch_embed.proj.bias": (d,)}
    for i in range(24):
        p = f"blocks.{i}."
        s |= {p + n: (d,) for n in ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "ls1.gamma", "ls2.gamma", "attn.proj.bias", "mlp.fc2.bias")}
        s |= {p + "attn.qkv.weight": (d * 3, d), p + "attn.qkv.bias": (d * 3,), p + "attn.proj.weight": (d, d),
              p + "mlp.fc1.weight": (d * 4, d), p + "mlp.fc1.bias": (d * 4,), p + "mlp.fc2.weight": (d, d * 4)}
    dino = weights(s)
    patch = {"learnable_paddings": r(5, d), "learnable_model.weight": r(d, 4, 14, 14), "learnable_model.bias": r(d)}
    enc = M.ImageEncoder(OPS, dim=d, heads=4, patches=9, dtype=torch.float32)
    enc.load_state_dict(Q.image_encoder(dino, patch), strict=True)
    rgb, alpha = torch.rand(1, 3, 42, 42), torch.rand(1, 1, 42, 42)
    norm = (rgb - torch.tensor(M.IMAGENET_MEAN).view(3, 1, 1)) / torch.tensor(M.IMAGENET_STD).view(3, 1, 1)
    x = F.conv2d(norm, dino["patch_embed.proj.weight"], dino["patch_embed.proj.bias"], 14).flatten(2).mT + dino["pos_embed"]
    x, features = torch.cat((dino["cls_token"], dino["reg_token"], x), 1), []
    for i in range(24):
        p = f"blocks.{i}."
        q, k, v = linear(dino, p + "attn.qkv", layer(dino, p + "norm1", x, 1e-6)).chunk(3, -1)
        x = x + dino[p + "ls1.gamma"] * linear(dino, p + "attn.proj", attend(q, k, v, 4))
        x = x + dino[p + "ls2.gamma"] * linear(dino, p + "mlp.fc2", F.gelu(linear(dino, p + "mlp.fc1", layer(dino, p + "norm2", x, 1e-6))))
        if i in (4, 11, 17, 23):
            features.append(x)
    f = F.layer_norm(torch.cat(features, -1), (d * 4,))
    g = F.conv2d(torch.cat((norm, alpha), 1), patch["learnable_model.weight"], patch["learnable_model.bias"], 14).flatten(2).mT
    close(enc(rgb, alpha, torch.float32), torch.cat((f, torch.cat((patch["learnable_paddings"][None], g), 1)), -1))


def test_voxel_decoder():
    s = {"input_linear.weight": (512, 32), "input_linear.bias": (512,), "net.init_query": (16, 16, 16, 512), "net.init_query_linear.weight": (512, 771),
         "net.init_query_linear.bias": (512,), "final_layer.norm_final.weight": (512,), "final_layer.norm_final.bias": (512,),
         "final_layer.linear.weight": (8, 512), "final_layer.linear.bias": (8,)}
    sd = weights(s | perceiver("net.encoder.blocks.0.", 512, 1024, 512, False, False))
    sd["net.zyx_pos_encoder.freq_bands"] = freqs = 2.0 ** torch.linspace(0, 6, 128)
    dec = M.VoxelDecoder(OPS, depth=1, dtype=torch.float32)
    dec.load_state_dict(Q.voxel_decoder(sd), strict=True)
    latent = r(1, 60, 32)
    axis = (torch.arange(16) + 0.5) / 8 - 1
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
    phase = (grid[..., None] * freqs).flatten(-2)
    x = sd["net.init_query"] + linear(sd, "net.init_query_linear", torch.cat((grid, phase.sin(), phase.cos()), -1))
    x = perceiver_forward(sd, "net.encoder.blocks.0.", x.reshape(1, 4096, 512), linear(sd, "input_linear", latent), False)
    x = linear(sd, "final_layer.linear", layer(sd, "final_layer.norm_final", x, 1e-6))
    close(dec(latent, M.sdpa), x[0].T.reshape(1, 8, 16, 16, 16))


def test_occupancy_decoder():
    s, dims = {}, (512, 128, 32)

    def conv(n, i, o):
        s[n + ".weight"], s[n + ".bias"] = (o, i, 3, 3, 3), (o,)

    def res(n, d):
        for j in (1, 2):
            s[f"{n}.norm{j}.weight"] = s[f"{n}.norm{j}.bias"] = (d,)
            conv(f"{n}.conv{j}", d, d)

    conv("input_layer", 8, 512); res("middle_block.0", 512); res("middle_block.1", 512)
    layout = [(512, None), (512, None), (512, 128), (128, None), (128, None), (128, 32), (32, None), (32, None)]
    for i, (d, up) in enumerate(layout):
        conv(f"blocks.{i}.conv", d, up * 8) if up else res(f"blocks.{i}", d)
    s["out_layer.0.weight"] = s["out_layer.0.bias"] = (dims[-1],)
    conv("out_layer.2", 32, 1)
    sd = {k: r(v) / (v[1] * 27) ** 0.5 if len(v) == 5 else r(v) for k, v in s.items()}
    dec = M.OccupancyDecoder(OPS, dtype=torch.float32)
    dec.load_state_dict(Q.occupancy_decoder(sd), strict=True)

    def c(n, x):
        return F.conv3d(x, sd[n + ".weight"], sd[n + ".bias"], padding=1)

    def norm(n, x):
        return F.silu(layer(sd, n, x.movedim(1, -1), 1e-5).movedim(-1, 1))

    def block(n, x):
        return x + c(n + ".conv2", norm(n + ".norm2", c(n + ".conv1", norm(n + ".norm1", x))))

    z = r(1, 8, 4, 4, 4)
    x = block("middle_block.1", block("middle_block.0", c("input_layer", z)))
    for i, (d, up) in enumerate(layout):
        if up:
            h = c(f"blocks.{i}.conv", x)
            b, ch, n = 1, up, h.shape[-1]
            x = torch.empty(b, ch, n * 2, n * 2, n * 2)
            for j in range(8):  # channel index = 8 c + 4 z + 2 y + x
                x[:, :, j >> 2::2, (j >> 1) & 1::2, j & 1::2] = h[:, j::8]
        else:
            x = block(f"blocks.{i}", x)
    close(dec(z), c("out_layer.2", norm("out_layer.0", x))[0, 0])


def test_gaussian_decoder():
    def head(n, out):
        return {n + ".0.weight": (512,), n + ".0.bias": (512,), n + ".1.w12.weight": (1024, 512), n + ".1.w3.weight": (512, 512),
                n + ".2.norm_final.weight": (512,), n + ".2.norm_final.bias": (512,), n + ".2.linear.weight": (out, 512), n + ".2.linear.bias": (out,)}

    sd = weights({"point_linear.weight": (512, 195), "point_linear.bias": (512,)} | head("point_mlp", 512) | head("gs_output_shape_mlp", 640)
                 | head("gs_output_color_mlp", 3136) | perceiver("perceiver.blocks.0.", 512, 512, 32, True, True))
    sd["xyz_encoding.freq_bands"] = freqs = 2.0 ** torch.linspace(0, 12, 32)
    dec = M.GaussianDecoder(OPS, depth=1, dtype=torch.float32)
    dec.load_state_dict(Q.gaussian_decoder(sd), strict=True)

    def run(n, x):
        a, b = linear(sd, n + ".1.w12", layer(sd, n + ".0", x, 1e-6)).chunk(2, -1)
        return linear(sd, n + ".2.linear", layer(sd, n + ".2.norm_final", linear(sd, n + ".1.w3", F.silu(a) * b), 1e-6))

    voxels = torch.unique(torch.randint(20, 40, (300, 3)), dim=0)
    latent, xyz = r(1, 60, 32), (voxels + 0.5) / 32 - 1
    phase = (xyz[..., None] * freqs).flatten(-2)
    x = run("point_mlp", linear(sd, "point_linear", torch.cat((xyz, phase.sin(), phase.cos()), -1)))[None]
    same = [(torch.floor(xyz * 4 + o)[:, None] == torch.floor(xyz * 4 + o)[None]).all(-1) for o in (0, 0.5)]
    x = perceiver_forward(sd, "perceiver.blocks.0.", x, latent, True, same)[0]
    features, centers = dec(latent, voxels, M.sdpa)
    close(features, x)
    shape, color = run("gs_output_shape_mlp", x).view(-1, 64, 10), run("gs_output_color_mlp", x).view(-1, 64, 49)
    pos, scale, rot, opacity, sh = dec.activate(features, centers)
    close(pos, (xyz[:, None] + (shape[..., :3].sigmoid() * 2 - 1) * 0.05).reshape(-1, 3))
    close(rot, F.normalize(shape[..., 3:7], dim=-1).reshape(-1, 4), 1e-3)
    close(scale, ((shape[..., 7:].sigmoid() * 0.01) ** 2 + 1e-6).sqrt().reshape(-1, 3))
    close(opacity, (color[..., :1] + 0.1).sigmoid().reshape(-1, 1))
    close(sh, color[..., 1:].reshape(-1, 16, 3), 1e-3)
