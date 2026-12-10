# SAM 3D Objects

SAM 3D Objects (Meta) turns one photo and a mask of an object into a 3D object: a set of 3D Gaussians you can turn around.
A front end (MoGe) estimates the photo's point map. A geometry flow then makes the object's voxels and its pose, and a texture flow makes a latent on those voxels.
A decoder turns that latent into Gaussians (a standard 3DGS PLY).

The implementation is experimental (`models/experimental/sam3d_objects/`, the front end in `models/experimental/moge/`).

**References**: [paper and code](https://github.com/facebookresearch/sam-3d-objects),
[checkpoints](https://huggingface.co/facebook/sam-3d-objects). The SAM License covers the weights and the official code.

## Running it

Two programs, run one after the other:

```bash
sam3d-preprocess-run --image photo.png --out pre/ --moge-ckpt data/ckpts/moge-vitl --fp16
sam3d-objects-run --input pre/ --out out/ --ckpt data/ckpts/sam3d-objects \
    --ss-steps 4 --ss-shortcut --slat-steps 12 [--fast texture]
```

- `photo.png` holds the mask in its alpha channel, or pass `--mask FILE`.
- `out/object.ply` is the object. `out/result.json` holds the voxel and Gaussian counts, the pose, and the time of each stage.
- The program prints progress lines (`[vai3d] shape i/N`, `[vai3d] texture i/N`) that the app reads.
- FP16 is the default; `--fp32` is for checks on the desktop only.

The official pipeline runs 25 steps for each flow. The app uses the checkpoint's distilled geometry mode (`--ss-shortcut`, 4 steps, no CFG) and 12 texture steps.

## Fast mode

`--fast texture` lets some texture steps reuse the network's output instead of running the network.
It is re-implemented from the equations of Fast-SAM3D ([arXiv 2602.05293](https://arxiv.org/abs/2602.05293)); no code was taken.

- **Skipped step**: the output is the straight line through the last two computed outputs (the paper's first-order Taylor step).
- **Which steps**: the relative change between the last two computed outputs, scaled by each step, is summed since the last computed step.
  A step runs the network once the sum reaches `--fast-threshold` (0.5), or after `--fast-max-skips` (1) skipped steps in a row.
- **Always computed**: the first two steps, the last one, and the first step where CFG turns on or off.

Without `--fast` the flows are unchanged: the PLY is byte-identical to a run without this feature.

Measured with the app's schedule, FP16. PSNR compares 8 rendered views of the fast object with the full one.

| | Texture steps run | Texture | Whole run | PSNR |
|---|---:|---:|---:|---:|
| Mac (M3 Pro), dog | 12 → 7 | 29.6 → 17.6 s | 54.2 → 42.5 s | 46.1 dB |
| Mac (M3 Pro), person | 12 → 7 | 18.6 → 11.3 s | 42.7 → 35.0 s | 45.4 dB |
| Phone (Samsung, Xclipse GPU), dog | 12 → 7 | 111.8 → 76.7 s | | |
| Phone (Samsung, Xclipse GPU), person | 12 → 7 | 88.4 → 55.3 s | | |

The phone's whole-run times vary with its temperature, so only the texture stage is compared there.

`--fast shape` exists, but in the 4-step distilled mode it has nothing safe to skip.
A forced skip changes the voxels (11,649 → 12,501 on the dog) and the views drop to about 28 dB.

## Conformance

`models/experimental/sam3d_objects/conformance.py` checks the port against the official pipeline's stage dumps.
It checks the geometry and the texture stages, in FP16 and FP32, with must-fail mutations, on four objects.
Fast mode is not part of it: the goldens are the official 25-step flows.
