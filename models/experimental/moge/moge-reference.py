"""MoGe v1 ViT-L (Ruicheng/moge-vitl, MIT): stage-level goldens from the ORIGINAL model (FP32, CPU).

The `moge` package is imported as installed (microsoft/MoGe at the commit SAM 3D Objects pins,
a8c37341); nothing is copied from it. The model is MoGeModel.from_pretrained on the HF snapshot's
model.pt and runs as SAM 3D Objects' depth model calls it: infer(image, force_projection=False),
FP32 (use_fp16=False, as the reference harness ran it). Forward hooks and a replay of the input
resizes record what a port needs between the input and the pointmap:

  ref_moge.safetensors
    image_resized [3, h, w]        bicubic antialiased resize to the token budget (before norm)
    image_14 [3, h14, w14]         normalized, bilinear antialiased to a multiple of 14
    pos_embed [1 + n, 1024]        DINOv2's pos_embed interpolated to the patch grid
    tokens [1 + n, 1024]           cls + patch embedding + position (block 0's input)
    block<j> [1 + n, 1024]         raw block outputs (j in 0, 11, 20, 23)
    feat<i> [n, 1024]              get_intermediate_layers: blocks 20..23, normed, cls dropped
    head.proj [512, ph, pw]        sum of the four 1x1 projections
    head.up<i> [C, ., .]           each upsample block's output
    head.interp [64, h, w]         the bilinear resize to the image size (before uv)
    head.points [3, h, w], head.mask [1, h, w]  raw head outputs
    out.points [H, W, 3]           forward(): resized to the input size, exp remap
    out.mask [H, W]                forward(): mask logits at the input size
    lr.points [64, 64, 3], lr.uv [64, 64, 2], lr.mask [64, 64]   recover_focal_shift's input
    focal [1], shift [1], intrinsics [3, 3]
    points [H, W, 3]               infer()'s points: + shift, masked (inf)
    mask [H, W]                    mask > 0.5 (as float)
    pointmap [3, H, W]             SAM 3D's camera convention (x, y negated: PyTorch3D's
                                   look_at rotation, which turns the inf rows into NaN)

The last must equal the case's 01_pointmap (the official pipeline's); the script reports it.

    python -I moge-reference.py --case <golden dir with 00_input> --out <dir> [--threads 10]
    python -I moge-reference.py --image <rgb> --mask <mask> --case <new dir> --out <dir>   (MoGe only)
"""

import argparse
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, type=Path, help="folder with 00_input.safetensors (and 01_pointmap)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", type=Path, default=None, help="model.pt (default: the HF cache's Ruicheng/moge-vitl)")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--image", type=Path, help="make the case's 00_input from this RGB image ...")
    ap.add_argument("--mask", type=Path, help="... with this mask (nonzero = object) as alpha")
    a = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from moge.model.v1 import MoGeModel
    from moge.utils import geometry_torch

    model_pt = a.model
    if model_pt is None:
        snaps = Path.home() / ".cache/huggingface/hub/models--Ruicheng--moge-vitl/snapshots"
        model_pt = next(snaps.iterdir()) / "model.pt"
    model = MoGeModel.from_pretrained(str(model_pt)).eval()

    if a.image:   # a MoGe-only case: 00_input as SAM 3D's merge_image_and_mask makes it
        from PIL import Image
        rgb = np.array(Image.open(a.image).convert("RGB"))
        m = np.array(Image.open(a.mask))
        m = m[..., -1] if m.ndim == 3 else m
        rgba = np.concatenate([rgb, (m > 0).astype(np.uint8)[..., None] * 255], -1)
        a.case.mkdir(parents=True, exist_ok=True)
        save_file({"rgba": torch.from_numpy(np.ascontiguousarray(rgba))}, str(a.case / "00_input.safetensors"))
    rgba = load_file(str(a.case / "00_input.safetensors"))["rgba"]          # [H, W, 4] uint8
    image = (rgba.numpy() / 255).astype(np.float32)                        # as SAM 3D's image_to_float
    image = torch.from_numpy(image).permute(2, 0, 1).contiguous()[:3]       # [3, H, W]

    out = {}
    H, W = image.shape[-2:]

    # The input resizes, replayed as MoGeModel.forward does them (deterministic).
    min_tokens, max_tokens = model.num_tokens_range
    num_tokens = int(min_tokens + (9 / 9) * (max_tokens - min_tokens))
    f = ((num_tokens * 14 ** 2) / (H * W)) ** 0.5
    rw, rh = int(W * f), int(H * f)
    x = F.interpolate(image[None], (rh, rw), mode="bicubic", align_corners=False, antialias=True)
    out["image_resized"] = x[0]
    xn = (x - model.image_mean) / model.image_std
    x14 = F.interpolate(xn, (rh // 14 * 14, rw // 14 * 14), mode="bilinear", align_corners=False, antialias=True)
    out["image_14"] = x14[0]
    bb = model.backbone
    tok = bb.patch_embed(x14)
    out["pos_embed"] = bb.interpolate_pos_encoding(torch.cat((bb.cls_token.expand(1, -1, -1), tok), 1),
                                                   x14.shape[-2], x14.shape[-1])[0]

    hooks = []
    keep_blocks = (0, 11, 20, 23)

    def pre_block0(mod, inp):
        out["tokens"] = inp[0][0].clone()

    hooks.append(bb.blocks[0].register_forward_pre_hook(pre_block0))
    for j in keep_blocks:
        hooks.append(bb.blocks[j].register_forward_hook(
            lambda mod, inp, o, j=j: out.__setitem__(f"block{j}", o[0].clone())))
    for i, blk in enumerate(model.head.upsample_blocks):   # the head runs the block's layers one by one
        hooks.append(blk[-1].register_forward_hook(lambda mod, inp, o, i=i: out.__setitem__(f"head.up{i}", o[0].clone())))

    def pre_out(mod, inp):
        out["head.interp"] = inp[0][0, :-2].clone()

    hooks.append(model.head.output_block[0].register_forward_pre_hook(pre_out))
    hooks.append(model.head.output_block[0].register_forward_hook(lambda m, i, o: out.__setitem__("head.points", o[0].clone())))
    hooks.append(model.head.output_block[1].register_forward_hook(lambda m, i, o: out.__setitem__("head.mask", o[0].clone())))

    orig_inter = bb.get_intermediate_layers

    def inter(*args, **kw):
        r = orig_inter(*args, **kw)
        for i, (feat, _) in enumerate(r):
            out[f"feat{i}"] = feat[0].clone()
        ph, pw = x14.shape[-2] // 14, x14.shape[-1] // 14
        proj = sum(p(feat.permute(0, 2, 1).unflatten(2, (ph, pw)).contiguous()) for p, (feat, _) in zip(model.head.projects, r))
        out["head.proj"] = proj[0]
        return r

    bb.get_intermediate_layers = inter

    orig_fwd = model.forward

    def fwd(img, n):
        r = orig_fwd(img, n)
        out["out.points"] = r["points"][0].clone()
        out["out.mask"] = r["mask"][0].clone()
        return r

    model.forward = fwd

    orig_rfs = geometry_torch.recover_focal_shift

    def rfs(points, mask=None, focal=None, downsample_size=(64, 64)):
        uv = geometry_torch.normalized_view_plane_uv(points.shape[-2], points.shape[-3], dtype=points.dtype)
        out["lr.points"] = F.interpolate(points.permute(0, 3, 1, 2), downsample_size, mode="nearest").permute(0, 2, 3, 1)[0]
        out["lr.uv"] = F.interpolate(uv[None].permute(0, 3, 1, 2), downsample_size, mode="nearest")[0].permute(1, 2, 0)
        out["lr.mask"] = (F.interpolate(mask.float()[:, None], downsample_size, mode="nearest")[:, 0] > 0)[0].float()
        fo, sh = orig_rfs(points, mask, focal, downsample_size)
        out["focal"], out["shift"] = fo.reshape(1).clone(), sh.reshape(1).clone()
        return fo, sh

    import moge.model.v1 as v1
    v1.recover_focal_shift = rfs

    r = model.infer(image, force_projection=False, use_fp16=False)
    for h in hooks:
        h.remove()
    out["intrinsics"] = r["intrinsics"]
    out["points"] = r["points"]
    out["mask"] = r["mask"].float()

    # SAM 3D's camera convention: PyTorch3D's Transform3d().rotate(R).transform_points with
    # R = diag(-1, -1, 1) (look_at_view_transform(eye (0,0,-1), at 0, up (0,-1,0))): a row-vector
    # product, so an inf coordinate times R's zeros turns the whole row into NaN.
    pts = r["points"].reshape(-1, 3)
    R = torch.tensor([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]])
    pm = (pts @ R).reshape(H, W, 3).permute(2, 0, 1).contiguous()
    out["pointmap"] = pm

    a.out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().contiguous() for k, v in out.items()}, str(a.out / "ref_moge.safetensors"))
    print(f"tokens {num_tokens}: {H}x{W} -> {rh}x{rw} -> {x14.shape[-2]}x{x14.shape[-1]}; focal {out['focal'].item():.6f} "
          f"shift {out['shift'].item():.6f}")

    gold = a.case / "01_pointmap.safetensors"
    if gold.exists():
        g = load_file(str(gold))
        gp = g["pointmap"]
        same_nan = torch.equal(gp.isnan(), pm.isnan())
        fin = gp.isfinite() & pm.isfinite()
        d = (gp[fin] - pm[fin]).abs().max().item() if fin.any() else 0.0
        print(f"vs 01_pointmap: NaN pattern {'equal' if same_nan else 'DIFFERS'}, max |d| {d:.3e}; "
              f"intrinsics max |d| {(g['intrinsics'] - r['intrinsics']).abs().max().item():.3e}")


if __name__ == "__main__":
    main()
