import numpy as np
import torch
import torch.nn.functional as F


def test_front_of_the_object_faces_the_default_camera(geometry):
    # FLiTo: camera on +x, right is +y, up is +z. ComfyUI splat frame: camera on -z, right is +x, down is +y.
    points = torch.eye(3)
    zeros = torch.zeros(3, 1)
    out = geometry.to_splat_frame(points, points, F.pad(zeros + 1, (0, 3)), zeros, torch.zeros(3, 16, 3))[0]
    assert torch.equal(out, torch.tensor([[0.0, 0, -1], [1, 0, 0], [0, -1, 0]]))


def test_rotation_moves_covariance_and_view_dependent_color_together(geometry):
    from comfy_extras.nodes_gaussian_splat import _quat_to_mat
    r, _, _ = geometry.frame_rotation()
    q, sh = F.normalize(torch.randn(50, 4), dim=-1), torch.randn(50, 16, 3)
    _, _, q2, _, sh2 = geometry.to_splat_frame(torch.randn(50, 3), torch.rand(50, 3), q, torch.rand(50, 1), sh)
    assert torch.allclose(_quat_to_mat(q2), r @ _quat_to_mat(q), atol=1e-5)
    d = F.normalize(torch.randn(50, 3), dim=-1)
    before = torch.einsum("ni,nic->nc", geometry.sh_basis(d), sh)
    after = torch.einsum("ni,nic->nc", geometry.sh_basis(d @ r.T), sh2)
    assert torch.allclose(before, after, atol=1e-4)


def test_ply_holds_the_same_data_as_the_core_writer(geometry):
    from comfy_extras.nodes_gaussian_splat import _gaussian_ply_bytes, _parse_ply_gaussian
    for k in (1, 16):
        splat = (torch.randn(200, 3), torch.rand(200, 3) * 0.01 + 1e-3, F.normalize(torch.randn(200, 4), dim=-1),
                 torch.rand(200, 1), torch.randn(200, k, 3))
        ours, core = geometry.ply_file(*splat).read(), _gaussian_ply_bytes(*splat)
        header = [[line for line in f[:f.index(b"end_header")].split(b"\n") if not line.startswith(b"comment")] for f in (ours, core)]
        assert header[0] == header[1] and (ours.index(b"end_header\n") + 11) % 4 == 0
        for a, b in zip(_parse_ply_gaussian(ours), _parse_ply_gaussian(core)):
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)


def test_area_filter_matches_exact_box_average(geometry):
    x = torch.rand(6, 6)
    w = geometry.area_matrix(6, 3)
    assert torch.allclose(w @ x @ w.T, F.avg_pool2d(x[None, None], 2)[0, 0], atol=1e-6)
    assert torch.allclose(geometry.area_matrix(701, 518).sum(1), torch.ones(518), atol=1e-6)


def test_framing_fills_80_percent_and_ignores_the_background(geometry):
    image, mask = torch.full((600, 900, 3), 0.9), torch.zeros(600, 900)
    image[250:350, 620:820] = 0.25
    mask[250:350, 620:820] = 1
    out = geometry.frame_object(image, mask, 518, keep_optical_axis=False)
    ys, xs = (out[3] > 0.5).nonzero(as_tuple=True)
    assert abs((xs.max() - xs.min()).item() / 518 - 0.8) < 0.01
    assert abs((xs.max() + xs.min()).item() / 2 - 258.5) < 3 and abs((ys.max() + ys.min()).item() / 2 - 258.5) < 3
    assert torch.allclose(out[:3], out[3:] * 0.25, atol=1e-6)  # no 0.9 background anywhere, edges included
    axis = geometry.frame_object(image, mask, 518)
    ys, xs = (axis[3] > 0.5).nonzero(as_tuple=True)
    assert abs((ys.max() + ys.min()).item() / 2 - 258.5) < 3 and xs.min() > 259  # still right of the center
