"""MoGe v1 ViT-L (Ruicheng/moge-vitl, MIT): the published checkpoint as safetensors for vAi.

The HF repo publishes one torch pickle, model.pt: {"model_config": {...}, "model": state_dict}, FP32.
vAi reads safetensors, so this rewrites the state dict tensor by tensor (values and dtype as published,
nothing cast, fused or quantized: vAi's FP16 mode casts at load time) and keeps model_config as JSON in
the file's metadata. backbone.mask_token (training only) is kept; the loader ignores it.

    python -I convert-checkpoint.py [--model <snapshot>/model.pt] [--out data/ckpts/moge-vitl]

The default --model is the HF cache's snapshot (`hf download Ruicheng/moge-vitl model.pt`).
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

SNAPSHOTS = Path.home() / ".cache/huggingface/hub/models--Ruicheng--moge-vitl/snapshots"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[3] / "data/ckpts/moge-vitl")
    a = ap.parse_args()
    model = a.model or next(SNAPSHOTS.iterdir()) / "model.pt"
    a.out.mkdir(parents=True, exist_ok=True)

    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    ck = torch.load(model, map_location="cpu", weights_only=True)
    sd = {k: v.contiguous() for k, v in ck["model"].items()}
    meta = {"source": f"Ruicheng/moge-vitl model.pt sha256 {sha}", "model_config": json.dumps(ck["model_config"])}
    save_file(sd, str(a.out / "model.safetensors"), metadata=meta)
    print(f"{len(sd)} tensors, {sum(v.numel() for v in sd.values()) / 1e6:.1f} M params, "
          f"dtypes {sorted({str(v.dtype) for v in sd.values()})}; config {ck['model_config']}")


if __name__ == "__main__":
    main()
