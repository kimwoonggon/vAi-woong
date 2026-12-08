"""SAM 3D Objects, geometry stage: stage-level goldens from the ORIGINAL modules (FP32, CPU).

The official sam3d_objects code is imported from a checkout (--official, read only: nothing is
copied from it) and its modules are built from the published yaml files and checkpoints, as the
official InferencePipeline builds them. This script does not run the whole pipeline: it takes the
pipeline's own stage dumps of one case (--case: 02_ss_input, 03_ss_cond, 04_ss_noise,
05_ss_steps, 07_ss_decoder, 08_pose, written by the official pipeline run on the CPU with
injected noise) and adds what a port needs between them:

  ref_cond.safetensors   condition embedder: DINOv2 tokens per input before the projection,
                         DINO block outputs (image crop), the point-patch tokens, every group
                         after its projection net + idx_emb, and the fused 7528 x 1024 tokens
                         (which must equal 03_ss_cond)
  ref_flow.safetensors   the MoT flow (SparseStructureFlowTdfyWrapper) at chosen Euler steps,
                         teacher forced on 05_ss_steps: the conditional and the zero-condition
                         velocity, the time embedding, and per-block hidden states at step 0;
                         the guided Euler update is checked against the next golden step
  ref_decoder.safetensors  ss_decoder logits from 06's shape latent (must equal 07) and its
                         first conv / middle block outputs

Environment: the official repo's requirements (torch 2.5.1, hydra-core, omegaconf, timm, loguru),
a local facebookresearch/dinov2 clone (torch.hub source=local, --dinov2), and the HF snapshot of
facebook/sam-3d-objects (gated; checkpoints/*.yaml, ss_generator.ckpt, ss_decoder.ckpt). spconv,
kaolin and the other CUDA / post-processing packages are imported by the official module tree but
not used by these modules: they are served as inert stubs here (calling into one raises).

    python sam3d-reference.py --official <repo> --dinov2 <clone> --case <golden dir> --out <dir>
"""

import argparse
import importlib.abc
import importlib.machinery
import os
import sys
import time
import types
from pathlib import Path

HF_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--facebook--sam-3d-objects/snapshots"
    / "2e73555018d2741ccd486e56c24fac41155a1dc6/checkpoints"
)

STUBS = ("spconv", "kaolin", "open3d", "pyvista", "pymeshfix", "xatlas", "igraph", "gsplat",
         "nvdiffrast", "diffoctreerast", "diff_gaussian_rasterization", "vox2seq", "torchsparse",
         "utils3d", "pytorch3d")


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        raise RuntimeError("stubbed dependency used at run time")

    def __getattr__(self, item):
        return _Stub()


class _StubModule(types.ModuleType):
    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return _Stub


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in STUBS:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        mod = _StubModule(spec.name)
        mod.__path__ = []
        return mod

    def exec_module(self, module):
        pass


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True, type=Path, help="facebookresearch/sam-3d-objects checkout")
    ap.add_argument("--dinov2", required=True, type=Path, help="facebookresearch/dinov2 clone (hub source)")
    ap.add_argument("--ckpt", type=Path, default=HF_SNAPSHOT, help="HF snapshot checkpoints/")
    ap.add_argument("--case", required=True, type=Path, help="the pipeline's stage dumps of one case")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", default="0,1,12,18,19,24", help="Euler steps to evaluate")
    ap.add_argument("--hidden-blocks", default="0,1,11,23", help="MoT blocks whose output is kept (step 0)")
    ap.add_argument("--threads", type=int, default=8)
    return ap.parse_args()


def main():
    a = parse_args()
    os.environ.setdefault("LIDRA_SKIP_INIT", "true")
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
    sys.meta_path.insert(0, _StubFinder())
    sys.path.insert(0, str(a.official))

    import numpy as np
    import torch
    from hydra.utils import instantiate
    from omegaconf import DictConfig, ListConfig, OmegaConf
    from safetensors.torch import load_file, save_file

    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    def walk(node, fn):
        fn(node)
        if isinstance(node, DictConfig):
            for k in list(node.keys()):
                walk(node[k], fn)
        elif isinstance(node, ListConfig):
            for v in node:
                walk(v, fn)

    def patch(node):   # FP32, DINOv2 from the local clone, weights from the checkpoint
        if isinstance(node, DictConfig):
            if "use_fp16" in node:
                node["use_fp16"] = False
            tgt = node.get("_target_", None) if "_target_" in node else None
            if isinstance(tgt, str) and tgt.endswith("embedder.dino.Dino"):
                node["repo_or_dir"] = str(a.dinov2)
                node["source"] = "local"
                node["backbone_kwargs"] = {"pretrained": False}

    cfg = OmegaConf.load(a.ckpt / "ss_generator.yaml")
    walk(cfg, patch)
    t0 = time.time()
    fuser = instantiate(cfg.module.condition_embedder.backbone).eval()
    generator = instantiate(cfg.module.generator.backbone).eval()
    dcfg = OmegaConf.load(a.ckpt / "ss_decoder.yaml")
    walk(dcfg, patch)
    decoder = instantiate(dcfg).eval()

    sd = torch.load(a.ckpt / "ss_generator.ckpt", map_location="cpu", weights_only=True, mmap=True)["state_dict"]

    def sub(prefix):
        return {k[len(prefix):]: v.float() for k, v in sd.items() if k.startswith(prefix)}

    r = fuser.load_state_dict(sub("_base_models.condition_embedder."), strict=True)
    r = generator.load_state_dict(sub("_base_models.generator."), strict=False)
    print("generator load: missing", r.missing_keys[:5], "unexpected", r.unexpected_keys[:5], flush=True)
    assert not r.unexpected_keys and not [k for k in r.missing_keys if "backbone" in k]
    dsd = torch.load(a.ckpt / "ss_decoder.ckpt", map_location="cpu", weights_only=True)
    decoder.load_state_dict({k: v.float() for k, v in dsd.items()}, strict=True)
    decoder.float()
    print(f"[load] {time.time() - t0:.1f}s", flush=True)

    case = a.case
    ss_in = load_file(case / "02_ss_input.safetensors")
    gold_cond = load_file(case / "03_ss_cond.safetensors")["tokens"]

    # ------------------------------------------------------------------ condition
    out = {}
    dino = fuser.module_list[0]
    hooks, kept = [], {}
    for j in (0, 11, 23):
        hooks.append(dino.backbone.blocks[j].register_forward_hook(
            lambda m, i, o, j=j: kept.__setitem__(j, o.detach().clone())))
    t0 = time.time()
    groups = []
    for i, (emb, info) in enumerate(fuser.embedder_list):
        for kw, grp in info:
            raw = emb(ss_in[kw])
            out[f"raw.{kw}"] = raw[0].contiguous()
            if i == 0 and kw == "image":
                for j, v in kept.items():
                    out[f"dino_block{j}.image"] = v[0].contiguous()
            tok = fuser.projection_nets[i](raw)
            tok = tok + fuser.idx_emb[fuser.positional_embed_map[grp] : fuser.positional_embed_map[grp] + 1, None]
            out[f"group.{kw}"] = tok[0].contiguous()
            groups.append(tok)
    for h in hooks:
        h.remove()
    cond = torch.cat(groups, dim=1)
    full = fuser(**{k: ss_in[k] for k in ("image", "rgb_image", "mask", "rgb_image_mask", "pointmap", "rgb_pointmap")})
    out["cond"] = full[0].contiguous()
    print(f"[cond] {time.time() - t0:.1f}s  vs 03_ss_cond max|d| {float((full - gold_cond).abs().max()):.3e}"
          f"  (group-wise rebuild max|d| {float((cond - full).abs().max()):.3e})", flush=True)
    save_file(out, str(a.out / "ref_cond.safetensors"))

    # ------------------------------------------------------------------ flow
    backbone = generator.reverse_fn.backbone
    noise = load_file(case / "04_ss_noise.safetensors")
    steps = load_file(case / "05_ss_steps.safetensors")
    names = list(noise.keys())
    n_steps = len([k for k in steps if k.endswith(".t")])
    t_seq = np.linspace(0, 1, n_steps + 1)
    t_seq = t_seq / (1 + (3 - 1) * (1 - t_seq))   # rescale_t 3, as the pipeline runs it
    strength = 7.0
    out = {"t_seq": torch.tensor(t_seq)}

    def x_at(i):   # the state the step-i evaluation reads
        if i == 0:
            return {k: noise[k].clone() for k in names}
        return {k: steps[f"step{i - 1:02d}.{k}"].clone() for k in names}

    hidden = [int(b) for b in a.hidden_blocks.split(",") if b]
    for i in [int(s) for s in a.steps.split(",")]:
        x = x_at(i)
        t = torch.tensor([t_seq[i] * 1000.0], dtype=torch.float32)
        d = torch.tensor([0.0], dtype=torch.float32)
        kept = {}
        hooks = []
        if i == 0:
            for b in hidden:
                hooks.append(backbone.blocks[b].register_forward_hook(
                    lambda m, inp, o, b=b: kept.__setitem__(b, {k: v.detach().clone() for k, v in o.items()})))
            temb = backbone.t_embedder(t) + backbone.d_embedder(d)
            out["step00.temb"] = temb[0].contiguous()
            out["step00.mod0"] = backbone.blocks[0].adaLN_modulation(temb)[0].contiguous()
        t1 = time.time()
        vc = backbone(x, t, gold_cond, d=d)
        for h in hooks:
            h.remove()
        for b, o in kept.items():
            for k, v in o.items():
                out[f"step00.block{b}.{k}"] = v[0].contiguous()
        use_cfg = 0 <= float(t) <= 500
        line = f"[flow step {i:02d}] t {float(t):8.3f} cond {time.time() - t1:.1f}s"
        if use_cfg:
            t1 = time.time()
            vu = backbone(x, t, gold_cond, d=d, cfg=True)
            v = {k: (1 + strength) * vc[k] - strength * vu[k] for k in names}
            line += f" uncond {time.time() - t1:.1f}s"
        else:
            vu, v = None, vc
        dt = t_seq[i + 1] - t_seq[i]
        err = max(float((x[k] + dt * v[k] - steps[f"step{i:02d}.{k}"]).abs().max()) for k in names)
        print(line + f"  Euler update vs 05 step {i:02d} max|d| {err:.3e}", flush=True)
        for k in names:
            out[f"step{i:02d}.vcond.{k}"] = vc[k][0].contiguous()
            if vu is not None:
                out[f"step{i:02d}.vuncond.{k}"] = vu[k][0].contiguous()
        save_file(out, str(a.out / "ref_flow.safetensors"))

    # ------------------------------------------------------------------ ss_decoder
    lat = load_file(case / "06_ss_latent.safetensors")["shape"]
    x = lat.permute(0, 2, 1).contiguous().view(1, 8, 16, 16, 16)
    out = {"decoder_input": x[0].contiguous()}
    h = decoder.input_layer(x)
    out["input_layer"] = h[0].contiguous()
    h = decoder.middle_block(h)
    out["middle_block"] = h[0].contiguous()
    logits = decoder(x)
    out["occupancy_logits"] = logits[0].contiguous()
    gold = load_file(case / "07_ss_decoder.safetensors")["occupancy_logits"]
    print(f"[decoder] vs 07 max|d| {float((logits - gold).abs().max()):.3e}", flush=True)
    save_file(out, str(a.out / "ref_decoder.safetensors"))
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
