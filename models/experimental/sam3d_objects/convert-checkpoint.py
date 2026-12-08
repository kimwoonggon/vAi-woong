"""SAM 3D Objects: the published checkpoints as safetensors for vAi (values untouched).

facebook/sam-3d-objects publishes torch pickles (checkpoints/*.ckpt). vAi reads safetensors, so
this rewrites them, tensor by tensor, at the dtype they were published in (ss_generator and
slat_generator FP32; ss_decoder FP32 with FP16 conv weights; slat_decoder_gs / _gs_4 FP32 with
FP16 transformer blocks). Nothing is cast, fused or quantized: vAi's FP16 mode casts at load time.

What is left out, and why:
- condition_embedder.module_list.1 (the mask's DINOv2): the same values as module_list.0 (the
  image's), checked here tensor by tensor; the port runs one DINOv2 for both.
- slat_generator's DINOv2 (both copies): the same values as ss_generator's, checked here; the
  texture stage reads the geometry stage's DINOv2 features (the two stages' inputs are equal).
- _base_models.decoder.* inside ss_generator.ckpt: a decoder copy the pipeline does not use
  (InferencePipeline decodes with ss_decoder.ckpt; the two differ).
- the "_base_models." prefix; ss_decoder.ckpt's keys get "ss_decoder.", slat_generator.ckpt's
  "slat.", the Gaussian decoders' "slat_decoder_gs." / "slat_decoder_gs_4." (one checkpoint
  folder: the names must not collide).
- slat_decoder_mesh and the encoders: not ported (the mesh decoder is out of scope).

    python convert-checkpoint.py [--ckpt <HF snapshot>/checkpoints] [--out data/ckpts/sam3d-objects]

The HF repo is gated: accept the license on huggingface.co/facebook/sam-3d-objects, `hf auth
login`, then `hf download facebook/sam-3d-objects --revision 2e73555018d2741ccd486e56c24fac41155a1dc6`.
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

REVISION = "2e73555018d2741ccd486e56c24fac41155a1dc6"
HF_SNAPSHOT = (
    Path.home() / ".cache/huggingface/hub/models--facebook--sam-3d-objects/snapshots" / REVISION / "checkpoints"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=HF_SNAPSHOT)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[3] / "data/ckpts/sam3d-objects")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    sd = torch.load(a.ckpt / "ss_generator.ckpt", map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    out = {}
    m0 = "_base_models.condition_embedder.module_list.0."
    m1 = "_base_models.condition_embedder.module_list.1."
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor) or k.startswith("_base_models.decoder."):
            continue
        if k.startswith(m1):
            twin = sd[m0 + k[len(m1):]]
            if not torch.equal(v, twin):
                raise SystemExit(f"{k} differs from the image DINOv2: the two cannot share weights")
            continue
        out[k[len("_base_models."):]] = v.contiguous()
    save_file(out, str(a.out / "ss_generator.safetensors"), metadata={"source": f"facebook/sam-3d-objects@{REVISION} ss_generator.ckpt"})
    print(f"ss_generator: {len(out)} tensors ({sum(v.numel() for v in out.values()) / 1e9:.3f} B params)")

    dec = torch.load(a.ckpt / "ss_decoder.ckpt", map_location="cpu", weights_only=True)
    out = {f"ss_decoder.{k}": v.contiguous() for k, v in dec.items()}
    save_file(out, str(a.out / "ss_decoder.safetensors"), metadata={"source": f"facebook/sam-3d-objects@{REVISION} ss_decoder.ckpt"})
    print(f"ss_decoder: {len(out)} tensors")

    ss_dino = {k[len(m0):]: v for k, v in sd.items() if k.startswith(m0)}
    del sd
    sl = torch.load(a.ckpt / "slat_generator.ckpt", map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    out = {}
    for k, v in sl.items():
        if not isinstance(v, torch.Tensor):
            continue
        for m in (m0, m1):
            if k.startswith(m):
                if not torch.equal(v, ss_dino[k[len(m):]]):
                    raise SystemExit(f"{k} differs from ss_generator's DINOv2: the stages cannot share it")
                break
        else:
            out["slat." + k[len("_base_models."):]] = v.contiguous()
    save_file(out, str(a.out / "slat_generator.safetensors"), metadata={"source": f"facebook/sam-3d-objects@{REVISION} slat_generator.ckpt"})
    print(f"slat_generator: {len(out)} tensors ({sum(v.numel() for v in out.values()) / 1e9:.3f} B params)")

    for name in ("slat_decoder_gs", "slat_decoder_gs_4"):
        dec = torch.load(a.ckpt / f"{name}.ckpt", map_location="cpu", weights_only=True)
        out = {f"{name}.{k}": v.contiguous() for k, v in dec.items()}
        save_file(out, str(a.out / f"{name}.safetensors"), metadata={"source": f"facebook/sam-3d-objects@{REVISION} {name}.ckpt"})
        print(f"{name}: {len(out)} tensors")


if __name__ == "__main__":
    main()
