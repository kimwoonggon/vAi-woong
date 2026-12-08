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

With --parts texture (a separate run: the sparse convolutions need --harness, the CPU harness
folder whose cpu_shim serves a pure-PyTorch spconv, the one the goldens were made with), the
texture stage from 09_slat_cond, 10_slat_noise, 11_slat_steps and 12_slat_final:

  ref_slat_flow.safetensors  the SLAT flow (SLatFlowModelTdfyWrapper) at chosen Euler steps,
                         teacher forced on 11_slat_steps: the conditional and (inside the CFG
                         interval) zero-condition velocity, and at the first chosen step the
                         time embedding, the IO res blocks' and transformer blocks' outputs
                         and the coarse voxels
  ref_slat_gs.safetensors    slat_decoder_gs on 12's latent: the input (+ position), block
                         outputs, the out layer's raw features, and the Gaussians (= 13_gs)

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
    ap.add_argument("--dinov2", type=Path, help="facebookresearch/dinov2 clone (hub source), for geometry")
    ap.add_argument("--ckpt", type=Path, default=HF_SNAPSHOT, help="HF snapshot checkpoints/")
    ap.add_argument("--case", required=True, type=Path, help="the pipeline's stage dumps of one case")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", default="0,1,12,18,19,24", help="Euler steps to evaluate")
    ap.add_argument("--hidden-blocks", default="0,1,11,23", help="MoT blocks whose output is kept (step 0)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--parts", default="geometry", choices=["geometry", "texture"])
    ap.add_argument("--harness", type=Path, help="CPU harness folder (cpu_shim.py, spconv_torch.py), for texture")
    ap.add_argument("--slat-steps", default="0,12,13,24", help="SLAT Euler steps to evaluate")
    return ap.parse_args()


def texture(a):
    """The texture stage's finer goldens (see the module docstring)."""
    sys.path.insert(0, str(a.harness))
    import cpu_shim   # noqa: E402  (the goldens' own CPU shim: spconv in PyTorch, CUDA -> CPU)

    cpu_shim.install(a.threads)
    sys.path.insert(0, str(a.official))

    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from safetensors.torch import load_file, save_file

    torch.set_grad_enabled(False)
    a.out.mkdir(parents=True, exist_ok=True)

    def fp32(node):
        if isinstance(node, dict):
            return {k: fp32(v) for k, v in node.items() if k != "use_fp16"} | ({"use_fp16": False} if "use_fp16" in node else {})
        if isinstance(node, list):
            return [fp32(v) for v in node]
        return node

    t0 = time.time()
    gcfg = OmegaConf.to_container(OmegaConf.load(a.ckpt / "slat_generator.yaml"), resolve=True)
    flow = instantiate(fp32(gcfg["module"]["generator"]["backbone"]["reverse_fn"]["backbone"])).eval().float()
    sd = torch.load(a.ckpt / "slat_generator.ckpt", map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    pre = "_base_models.generator.reverse_fn.backbone."
    flow.load_state_dict({k[len(pre):]: v.float() for k, v in sd.items() if k.startswith(pre)}, strict=True)
    dcfg = OmegaConf.to_container(OmegaConf.load(a.ckpt / "slat_decoder_gs.yaml"), resolve=True)
    dec = instantiate(fp32(dcfg)).eval()
    dec.load_state_dict({k: v.float() for k, v in torch.load(a.ckpt / "slat_decoder_gs.ckpt", map_location="cpu", weights_only=True).items()}, strict=True)
    dec.float()
    print(f"[load] {time.time() - t0:.1f}s", flush=True)

    case = a.case
    cond = load_file(case / "09_slat_cond.safetensors")["tokens"]
    noise = load_file(case / "10_slat_noise.safetensors")["noise"]
    steps = load_file(case / "11_slat_steps.safetensors")
    final = load_file(case / "12_slat_final.safetensors")
    coords = final["coords"]
    n_steps = len([k for k in steps if k.endswith(".t")])
    t_seq = torch.linspace(0, 1, n_steps + 1, dtype=torch.float64)   # rescale_t 1
    strength = 1.0

    # ------------------------------------------------------------------ SLAT flow
    out = {"t_seq": t_seq}
    first = True
    for i in [int(s) for s in a.slat_steps.split(",") if s]:
        x = noise.clone() if i == 0 else steps[f"step{i - 1:02d}.x"].clone()
        t = torch.tensor([float(t_seq[i]) * 1000.0], dtype=torch.float32)
        kept, hooks = {}, []
        if first:
            named = [("in0", flow.input_blocks[0]), ("in1", flow.input_blocks[1]), ("out0", flow.out_blocks[0]),
                     ("out1", flow.out_blocks[1])] + [(f"block{b}", flow.blocks[b]) for b in (0, 1, 11, 23)]
            for name, m in named:
                hooks.append(m.register_forward_hook(lambda m, inp, o, name=name: kept.__setitem__(name, o)))
            out["temb"] = flow.t_embedder(t)[0].contiguous()
        t1 = time.time()
        vc = flow(x, t, cond, coords.numpy())
        for h in hooks:
            h.remove()
        if first:
            for name, o in kept.items():
                out[f"step{i:02d}.{name}"] = o.feats.contiguous()
            out["coarse_coords"] = kept["in1"].coords.contiguous()
            first = False
        line = f"[slat step {i:02d}] t {float(t):7.2f} cond {time.time() - t1:.1f}s"
        out[f"step{i:02d}.vcond"] = vc[0].contiguous()
        v = vc
        if 0 <= float(t) <= 500:
            t1 = time.time()
            vu = flow(x, t, cond, coords.numpy(), cfg=True)
            out[f"step{i:02d}.vuncond"] = vu[0].contiguous()
            v = (1 + strength) * vc - strength * vu
            line += f" uncond {time.time() - t1:.1f}s"
        dt = float(t_seq[i + 1] - t_seq[i])
        err = float((x + dt * v - steps[f"step{i:02d}.x"]).abs().max())
        print(line + f"  Euler update vs 11 step {i:02d} max|d| {err:.3e}", flush=True)
        save_file(out, str(a.out / "ref_slat_flow.safetensors"))

    # ------------------------------------------------------------------ slat_decoder_gs
    import sam3d_objects.model.backbone.tdfy_dit.modules.sparse as sp

    lat = sp.SparseTensor(feats=final["feats_denorm"].float(), coords=coords.int())
    kept, hooks = {}, []
    hooks.append(dec.blocks[0].register_forward_pre_hook(lambda m, inp: kept.__setitem__("input", inp[0])))
    for b in (0, 1, 11):
        hooks.append(dec.blocks[b].register_forward_hook(lambda m, inp, o, b=b: kept.__setitem__(f"block{b}", o)))
    hooks.append(dec.out_layer.register_forward_hook(lambda m, inp, o: kept.__setitem__("raw", o)))
    t1 = time.time()
    g = dec(lat)[0]
    for h in hooks:
        h.remove()
    out = {k: v.feats.contiguous() for k, v in kept.items()}
    out.update({"xyz": g.get_xyz, "features_dc": g._features_dc, "scaling": g.get_scaling,
                "rotation": g.get_rotation, "opacity": g.get_opacity})
    out = {k: v.contiguous() for k, v in out.items()}
    gold = load_file(case / "13_gs.safetensors")
    err = max(float((out[k] - gold[k]).abs().max()) for k in ("xyz", "features_dc", "scaling", "rotation", "opacity"))
    print(f"[gs decoder] {time.time() - t1:.1f}s  vs 13_gs max|d| {err:.3e}", flush=True)
    save_file(out, str(a.out / "ref_slat_gs.safetensors"))
    print("[done]", flush=True)


def main():
    a = parse_args()
    if a.parts == "texture":
        return texture(a)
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
