"""Image framing on the way in, splat orientation and PLY bytes on the way out."""

from functools import lru_cache
from io import BytesIO
import math

import numpy as np
import torch
import torch.nn.functional as F

FILL_RATIO = 0.8
ALPHA_THRESHOLD = 0.8
# FLiTo is z-up with the input camera on +x and image-right on +y. ComfyUI splats are x-right, y-down, z-forward.
TO_SPLAT = ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0))


def area_matrix(source, target):
    """(target, source) weights of an exact box filter, the filter Apple's demo uses to shrink the crop."""
    edges = torch.arange(target + 1, dtype=torch.float64) * source / target
    cells = torch.arange(source, dtype=torch.float64)
    overlap = (torch.minimum(edges[1:, None], cells + 1) - torch.maximum(edges[:-1, None], cells)).clamp_min(0)
    return (overlap * target / source).float()


def frame_object(image, mask, size, keep_optical_axis=True):
    """Frame the object on a black square, filling 80% of it, as premultiplied RGB + alpha.

    image (H, W, 3) and mask (H, W) in [0, 1]. Returns (4, size, size). Filtering is alpha weighted, so the
    background color never bleeds into the silhouette. keep_optical_axis leaves the image center in the middle of
    the crop, as Apple's demo does; otherwise the object itself is centered.
    """
    ys, xs = (mask > ALPHA_THRESHOLD).nonzero(as_tuple=True)
    if not len(ys):
        raise ValueError("The mask is empty. FLiTo needs one object, white in the mask, on any background.")
    top, bottom, left, right = (int(v) for v in (ys.min(), ys.max(), xs.min(), xs.max()))
    h, w = mask.shape
    if keep_optical_axis:
        cy, cx = h / 2, w / 2
        extent = 2 * max(abs(bottom - cy), abs(top - cy), abs(right - cx), abs(left - cx))
    else:
        cy, cx = (top + bottom) / 2, (left + right) / 2
        extent = max(bottom - top, right - left, 1)
    side = max(int(extent / FILL_RATIO), 1)
    pad = (side - extent) * 0.5
    y0, x0 = int(cy - extent / 2 - pad), int(cx - extent / 2 - pad)
    y1, x1 = max(y0, 0), max(x0, 0)
    alpha = mask[y1:y0 + side, x1:x0 + side].float()
    rgb = image[y1:y0 + side, x1:x0 + side, :3].float()
    rgba = torch.cat((rgb.movedim(-1, 0) * alpha, alpha[None]))
    rgba = F.pad(rgba, (x1 - x0, side - (x1 - x0) - rgba.shape[2], y1 - y0, side - (y1 - y0) - rgba.shape[1]))
    if side > size:
        weights = area_matrix(side, size).to(rgba.device)
        rgba = weights @ rgba @ weights.T
    elif side < size:
        rgba = F.interpolate(rgba[None], size=(size, size), mode="bilinear", align_corners=False)[0]
    return rgba.clamp(0, 1)


def sh_basis(d):
    """The 16 real spherical harmonics of the 3D Gaussian Splatting code, for (N, 3) unit directions."""
    x, y, z = d.unbind(-1)
    c1, c2 = 0.4886025119029199, (1.0925484305920792, 0.31539156525252005, 0.5462742152960396)
    c3 = (0.5900435899266435, 2.890611442640554, 0.4570457994644658, 0.3731763325901154, 1.445305721320277)
    xx, yy, zz = x * x, y * y, z * z
    return torch.stack((
        torch.full_like(x, 0.28209479177387814),
        -c1 * y, c1 * z, -c1 * x,
        c2[0] * x * y, -c2[0] * y * z, c2[1] * (2 * zz - xx - yy), -c2[0] * x * z, c2[2] * (xx - yy),
        -c3[0] * y * (3 * xx - yy), c3[1] * x * y * z, -c3[2] * y * (4 * zz - xx - yy), c3[3] * z * (2 * zz - 3 * xx - 3 * yy),
        -c3[2] * x * (4 * zz - xx - yy), c3[4] * z * (xx - yy), -c3[0] * x * (xx - 3 * yy),
    ), -1)


@lru_cache(maxsize=1)
def frame_rotation():
    """Rotation matrix, its quaternion (wxyz) and the 16x16 matrix that rotates SH coefficients with it."""
    r = torch.tensor(TO_SPLAT, dtype=torch.float64)
    d = F.normalize(torch.randn(512, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)), dim=-1)
    # A rotated object shows, in direction d, what it showed before in direction R^T d.
    sh = torch.linalg.lstsq(sh_basis(d), sh_basis(d @ r)).solution
    w = math.sqrt(max(0.0, 1 + float(r.trace()))) / 2
    q = torch.tensor([w, *((r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w))])
    return r.float(), q.float(), sh.float()


def to_splat_frame(positions, scales, rotations, opacities, sh, sh_degree=3):
    r, q, sh_rotation = (t.to(positions.device) for t in frame_rotation())
    n = (sh_degree + 1) ** 2  # rotation never mixes degrees, so lower ones can be cut out first
    w, v = rotations[:, :1], rotations[:, 1:]
    turned = torch.cat((q[0] * w - (v * q[1:]).sum(-1, keepdim=True),
                        q[0] * v + w * q[1:] + torch.linalg.cross(q[1:].expand_as(v), v)), -1)
    return positions @ r.T, scales, turned, opacities, torch.einsum("ij,njc->nic", sh_rotation[:n, :n], sh[:, :n])


def ply_file(positions, scales, rotations, opacities, sh):
    """Standard 3DGS PLY as BytesIO. The body is one float32 matrix, filled in place inside the file's own buffer."""
    n, k = sh.shape[:2]
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", *(f"f_rest_{i}" for i in range(3 * (k - 1))),
             "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    lines = [f"element vertex {n}", *(f"property float {p}" for p in names), "end_header\n"]
    start = "ply\nformat binary_little_endian 1.0\n"
    pad = -len(start + "comment \n" + "\n".join(lines)) % 4  # float32 columns must start on a multiple of four
    header = (start + "comment " + "-" * pad + "\n" + "\n".join(lines)).encode("ascii")
    file = BytesIO()
    file.seek(len(header) + n * len(names) * 4 - 1)
    file.write(b"\0")
    file.seek(0)
    file.write(header)
    file.seek(0)
    if not n:
        return file
    body = np.frombuffer(file.getbuffer(), dtype="<f4", offset=len(header)).reshape(n, len(names))
    out = torch.from_numpy(body)
    out[:, 0:3] = positions
    out[:, 3:6] = 0
    out[:, 6:9] = sh[:, 0]
    out[:, 9:9 + 3 * (k - 1)] = sh[:, 1:].transpose(1, 2).flatten(1)
    out[:, -8] = torch.logit(opacities[:, 0].float(), eps=1e-6)
    out[:, -7:-4] = scales.float().log()
    out[:, -4:] = rotations
    return file
