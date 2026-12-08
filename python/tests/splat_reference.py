"""A PyTorch reference for the Gaussian splat renderer (models/experimental/splat).

It restates the kernels' math step by step, on the CPU, so each stage of the GPU
pipeline can be checked on its own: preprocess() (activation, projection,
culling, tile rectangle), pairs() (the (tile << 32 | depth, Gaussian) keys in
sorted order) and blend() (per-tile front-to-back alpha blending). render()
chains them. The math follows gsplat's conventions (EWA splatting, 0.3 low-pass
dilation, 16x16 tiles, alpha clamp 0.99, skip below 1/255, stop before T <= 1e-4).

dtype float32 tracks the GPU's rounding closely; float64 is the exact answer.
Everything here is a test helper: pyvai never imports it.
"""

import math

import numpy as np
import torch

SH_C0 = 0.28209479177387814
TILE = 16
ALPHA_MIN = 1.0 / 255.0
ALPHA_MAX = 0.99
T_MIN = 1e-4


def tiles_along(pixels):
    return (pixels + TILE - 1) // TILE


# --------------------------------------------------------------------------- scenes


def look_at(eye, target, up, fov_y_deg, width, height):
    """The renderer's camera [20]: world-to-camera row-major 4x4 (OpenCV axes:
    x right, y down, z forward), then fx, fy, cx, cy."""
    eye, target, up = (np.asarray(v, np.float64) for v in (eye, target, up))
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = right, down, forward
    view[:3, 3] = -view[:3, :3] @ eye
    f = 0.5 * height / math.tan(math.radians(fov_y_deg) / 2)
    return np.concatenate([view.reshape(-1), [f, f, width / 2, height / 2]]).astype(np.float32)


def random_cloud(n, seed=0, spread=1.0, log_scale=-3.5):
    """n Gaussians around the origin, raw parameters as the renderer takes them."""
    rng = np.random.default_rng(seed)
    return {
        "means": (spread * rng.standard_normal((n, 3))).astype(np.float32),
        "scales": (log_scale + 0.5 * rng.standard_normal((n, 3))).astype(np.float32),
        "quats": rng.standard_normal((n, 4)).astype(np.float32),
        "opacities": (0.5 + 1.5 * rng.standard_normal(n)).astype(np.float32),
        "colors": (1.5 * rng.standard_normal((n, 3))).astype(np.float32),
    }


# --------------------------------------------------------------------------- stages


def quat_to_rotmat(q):
    """Rotation matrices [N, 3, 3] from quaternions (w, x, y, z), any norm."""
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True))
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def preprocess(
    scene,
    camera,
    width,
    height,
    *,
    sh_colors=True,
    near_plane=0.01,
    eps2d=0.3,
    dtype=torch.float32,
    quat_order="wxyz",
    sigma_extent=3.0,
):
    """Per Gaussian: xy [N, 2], conic [N, 3], opacity [N], rect [N, 4] int64
    (min x, min y, max x, max y in tiles, max exclusive), depth [N], rgb [N, 3],
    tiles [N] int64 (0 when culled). quat_order and sigma_extent exist for the
    must-fail checks."""
    t = {k: torch.as_tensor(np.asarray(v), dtype=dtype) for k, v in scene.items()}
    cam = torch.as_tensor(np.asarray(camera), dtype=dtype)
    view = cam[:16].reshape(4, 4)
    W, tvec = view[:3, :3], view[:3, 3]
    fx, fy, cx, cy = cam[16], cam[17], cam[18], cam[19]
    tiles_x, tiles_y = tiles_along(width), tiles_along(height)

    p = t["means"] @ W.T + tvec
    opacity = 1 / (1 + torch.exp(-t["opacities"].reshape(-1)))

    q = t["quats"]
    if quat_order == "xyzw":
        q = q[:, [3, 0, 1, 2]]
    R = quat_to_rotmat(q)
    M = R * torch.exp(t["scales"])[:, None, :]  # columns scaled
    V = W @ (M @ M.transpose(1, 2)) @ W.T

    z = p[:, 2]
    rz = 1 / z
    lim_x_pos = (width - cx) / fx + 0.3 * (0.5 * width / fx)
    lim_x_neg = cx / fx + 0.3 * (0.5 * width / fx)
    lim_y_pos = (height - cy) / fy + 0.3 * (0.5 * height / fy)
    lim_y_neg = cy / fy + 0.3 * (0.5 * height / fy)
    tx = z * torch.minimum(lim_x_pos, torch.maximum(-lim_x_neg, p[:, 0] * rz))
    ty = z * torch.minimum(lim_y_pos, torch.maximum(-lim_y_neg, p[:, 1] * rz))
    zero = torch.zeros_like(z)
    j0 = torch.stack([fx * rz, zero, -fx * tx * rz * rz], -1)
    j1 = torch.stack([zero, fy * rz, -fy * ty * rz * rz], -1)
    a = (j0 * (V @ j0[..., None])[..., 0]).sum(-1) + eps2d
    b = (j0 * (V @ j1[..., None])[..., 0]).sum(-1)
    c = (j1 * (V @ j1[..., None])[..., 0]).sum(-1) + eps2d
    det = a * c - b * b

    rx = torch.ceil(sigma_extent * torch.sqrt(a.clamp_min(0)))
    ry = torch.ceil(sigma_extent * torch.sqrt(c.clamp_min(0)))
    xy = torch.stack([fx * p[:, 0] * rz + cx, fy * p[:, 1] * rz + cy], -1)

    visible = (z >= near_plane) & (opacity >= ALPHA_MIN) & (det > 0)
    visible &= ~((rx <= 0) & (ry <= 0))
    visible &= ~(
        (xy[:, 0] + rx <= 0)
        | (xy[:, 0] - rx >= width)
        | (xy[:, 1] + ry <= 0)
        | (xy[:, 1] - ry >= height)
    )
    min_x = torch.floor((xy[:, 0] - rx) / TILE).clamp(0, tiles_x)
    min_y = torch.floor((xy[:, 1] - ry) / TILE).clamp(0, tiles_y)
    max_x = torch.ceil((xy[:, 0] + rx) / TILE).clamp(0, tiles_x)
    max_y = torch.ceil((xy[:, 1] + ry) / TILE).clamp(0, tiles_y)
    rect = torch.stack([min_x, min_y, max_x, max_y], -1).nan_to_num(0).to(torch.int64)
    tiles = (rect[:, 2] - rect[:, 0]) * (rect[:, 3] - rect[:, 1])
    tiles = torch.where(visible, tiles, torch.zeros_like(tiles))

    inv_det = 1 / det
    conic = torch.stack([c * inv_det, -b * inv_det, a * inv_det], -1)
    rgb = t["colors"]
    if sh_colors:
        rgb = (rgb * SH_C0 + 0.5).clamp_min(0)
    return {
        "xy": xy,
        "conic": conic,
        "opacity": opacity,
        "rect": rect,
        "depth": z,
        "rgb": rgb,
        "tiles": tiles,
    }


def pairs(pre, width, reverse_depth=False):
    """Every (tile, depth, Gaussian) pair in the order the sort leaves them:
    by tile, then by the depth's float32 bits, then by Gaussian index (the
    stable sort keeps emission order). Returns (tile [P], gaussian [P],
    depth_bits [P]) as int64 numpy arrays. reverse_depth is a must-fail check."""
    tiles_x = tiles_along(width)
    rect = pre["rect"].numpy()
    count = pre["tiles"].numpy()
    depth_bits = pre["depth"].to(torch.float32).numpy().view(np.uint32).astype(np.int64)
    tile_ids, gauss = [], []
    for g in np.nonzero(count)[0]:
        x0, y0, x1, y1 = rect[g]
        ys, xs = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing="ij")
        tile_ids.append((ys * tiles_x + xs).reshape(-1))
        gauss.append(np.full(ys.size, g))
    if not tile_ids:
        empty = np.zeros(0, np.int64)
        return empty, empty, empty
    tile_ids = np.concatenate(tile_ids).astype(np.int64)
    gauss = np.concatenate(gauss).astype(np.int64)
    depth = depth_bits[gauss]
    order = np.lexsort((gauss, -depth if reverse_depth else depth, tile_ids))
    return tile_ids[order], gauss[order], depth[order]


def blend(
    pre,
    tile_ids,
    gauss,
    width,
    height,
    background=(0.0, 0.0, 0.0),
    dtype=torch.float32,
    alpha_max=ALPHA_MAX,
    t_min=T_MIN,
):
    """RGBA [height, width, 4]: per tile, front to back over its sorted Gaussians.
    alpha_max and t_min exist for the must-fail checks."""
    tiles_x, tiles_y = tiles_along(width), tiles_along(height)
    xy, conic, opacity, rgb = (pre[k].to(dtype) for k in ("xy", "conic", "opacity", "rgb"))
    bg = torch.tensor(background, dtype=dtype)
    image = torch.zeros(height, width, 4, dtype=dtype)
    image[..., :3] = bg
    starts = np.searchsorted(tile_ids, np.arange(tiles_x * tiles_y), side="left")
    ends = np.searchsorted(tile_ids, np.arange(tiles_x * tiles_y), side="right")
    for tile in range(tiles_x * tiles_y):
        ty, tx = divmod(tile, tiles_x)
        y0, x0 = ty * TILE, tx * TILE
        y1, x1 = min(y0 + TILE, height), min(x0 + TILE, width)
        ids = torch.as_tensor(gauss[starts[tile] : ends[tile]])
        if len(ids) == 0:
            continue
        py, px = torch.meshgrid(
            torch.arange(y0, y1, dtype=dtype) + 0.5,
            torch.arange(x0, x1, dtype=dtype) + 0.5,
            indexing="ij",
        )
        px, py = px.reshape(-1, 1), py.reshape(-1, 1)
        dx = xy[ids, 0][None] - px
        dy = xy[ids, 1][None] - py
        A, B, C = conic[ids].unbind(-1)
        sigma = 0.5 * (A[None] * dx * dx + C[None] * dy * dy) + B[None] * dx * dy
        alpha = torch.clamp_max(opacity[ids][None] * torch.exp(-sigma), alpha_max)
        valid = (sigma >= 0) & (alpha >= ALPHA_MIN)
        alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
        # cumprod multiplies in order, as the kernel does: T after each Gaussian.
        T_after = torch.cumprod(1 - alpha, dim=1)
        T_before = torch.cat([torch.ones_like(T_after[:, :1]), T_after[:, :-1]], 1)
        # The first valid Gaussian that would take T to T_MIN or below stops the pixel, unblended.
        stops = valid & (T_after <= t_min)
        none = torch.full_like(stops[:, 0], len(ids), dtype=torch.int64)
        first = torch.where(stops.any(1), stops.to(torch.int8).argmax(1), none)
        take = valid & (torch.arange(len(ids))[None] < first[:, None])
        weight = torch.where(take, alpha * T_before, torch.zeros_like(alpha))
        color = weight @ rgb[ids]
        T = torch.where(
            first < len(ids),
            T_before.gather(1, first.clamp_max(len(ids) - 1)[:, None])[:, 0],
            T_after[:, -1],
        )
        out = torch.cat([color + T[:, None] * bg[None], (1 - T)[:, None]], -1)
        image[y0:y1, x0:x1] = out.reshape(y1 - y0, x1 - x0, 4)
    return image.numpy()


def render(
    scene,
    camera,
    width,
    height,
    *,
    background=(0.0, 0.0, 0.0),
    dtype=torch.float32,
    reverse_depth=False,
    **kw,
):
    """The whole pipeline: RGBA [height, width, 4] float numpy."""
    pre = preprocess(scene, camera, width, height, dtype=dtype, **kw)
    tile_ids, gauss, _ = pairs(pre, width, reverse_depth=reverse_depth)
    return blend(pre, tile_ids, gauss, width, height, background, dtype)


# --------------------------------------------------------------------------- checks


def assert_image_close(got, want, rtol, atol, max_flip_fraction=5e-4, max_flip=0.02):
    """allclose per pixel, but for threshold flips.

    A Gaussian whose alpha lands within rounding of the 1/255 cut, or a pixel
    whose T lands on the 1e-4 stop, is skipped on one side and blended on the
    other; such a pixel then differs by up to ~alpha * color. Up to
    max_flip_fraction of the pixels may differ, each by at most max_flip; any
    real error (order, dilation, clamp) moves far more pixels than that.
    """
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, (got.shape, want.shape)
    bad = ~np.isclose(got, want, rtol=rtol, atol=atol).all(-1)
    worst = float(np.abs(got - want)[bad].max()) if bad.any() else 0.0
    assert bad.mean() <= max_flip_fraction and worst <= max_flip, (
        f"{int(bad.sum())} of {bad.size} pixels differ beyond rtol={rtol}, atol={atol} "
        f"(allowed {max_flip_fraction:.2%}); worst {worst:.3g} (allowed {max_flip})"
    )
