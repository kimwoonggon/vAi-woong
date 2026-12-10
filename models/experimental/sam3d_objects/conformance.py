"""SAM 3D Objects conformance (geometry and texture stages): the vAi port against Meta's official pipeline,
vAi / EVA only.

    python models/experimental/sam3d_objects/conformance.py static
    python models/experimental/sam3d_objects/conformance.py reference --ref-python <venv>/bin/python \
        --official <sam-3d-objects checkout>
    python models/experimental/sam3d_objects/conformance.py parity
    python models/experimental/sam3d_objects/conformance.py stamp-check --rev HEAD

A case folder data/verify/conformance/sam3d_objects/<case>/ holds the official pipeline's stage
dumps of one object (FP32 on the CPU, both flows' noise injected; 00_input .. 14_gs4, from the
inference harness that wraps InferencePipelinePointMap) and, under ref/, sam3d-reference.py's
finer dumps from the same official modules (DINOv2 tokens and blocks, the groups before the
idx embedding, single flow evaluations cond / zero-condition, MoT block states, the decoder's
first layers; with --parts texture, the SLAT flow's evaluations and block states and the
Gaussian decoder's). dog is a held-out case (no ref/: its texture is checked on the
pipeline's dumps only). reference regenerates ref/ (needs the official code: --official, the dinov2
checkout next to it via SAM3D_DINOV2, and facebook/sam-3d-objects' checkpoints converted by
convert-checkpoint.py). parity runs demo-sam3d-objects --verify in FP16 and FP32, the must-fail
mutations in both precisions, a corrupted golden, and the determinism and device checks.

The shared checker's corrupted-golden and determinism hooks are VLA-shaped (actions*, an action
chunk); this file swaps in the geometry's equivalents without changing the shared module.
"""

import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "tests"))
import model_conformance  # noqa: E402
from model_conformance import main  # noqa: E402

DINOV2 = os.environ.get("SAM3D_DINOV2", str(Path.home() / "src" / "dinov2"))
REF = ["--official", "{official}", "--dinov2", DINOV2, "--case", "{out}", "--out", "{out}/ref"]
# The texture refs need the CPU harness that made the goldens (its cpu_shim serves spconv in
# PyTorch): SAM3D_HARNESS, the reference/ folder of that harness.
HARNESS = os.environ.get("SAM3D_HARNESS", str(Path.home() / "vai-sam3d" / "models" / "experimental" / "sam3d_objects" / "reference"))
REF_TEXTURE = ["--parts", "texture", "--harness", HARNESS, "--official", "{official}", "--case", "{out}", "--out", "{out}/ref"]

# Must fail: DINOv2 without LayerScale, idx_emb crop / full swapped, the shape and pose streams'
# self-attention weights swapped, the shape stream attending the pose tokens, CFG as w vc - (w - 1) vu,
# no time rescale (rescale_t 1), t unscaled (not x 1000), (sin, cos) timestep features, the
# pixel shuffle's sub-position axes reversed.
MUTATIONS = ["no-layerscale", "idx-swap", "swap-streams", "unprotect", "cfg", "rescale",
             "time-scale", "temb-order", "shuffle-axes"]
# Texture must fail: the SLAT idx_emb crop / full swapped, no CFG, no position embedding, the
# 2x pooling as a plain mean (not torch's sum / (n + 1)), a res block's modulation without
# the + 1, the latent not de-normalized, the decoder's odd blocks unshifted, no Gaussian
# offset perturbation, the rotation without its lr 0.1.
TEXTURE_MUTATIONS = ["slat-idx-swap", "slat-cfg", "slat-pos", "slat-pool", "slat-emb", "slat-denorm",
                     "gs-shift", "gs-perturb", "gs-rot-lr"]


def _corrupt_copy(src, dst, delta=0.25):
    """A copy of a case whose golden final shape latent (06) is off by delta in its first value
    and whose golden occupancy logits (07) are all scaled by 1 + delta (rel L2 delta, far past
    the decoder's 2e-2 tier; one shifted value alone is lost in a rel L2 over 64^3 values):
    --verify must fail in either precision. The other dumps stay links to the originals."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in src.iterdir():
        (dst / f.name).symlink_to(f.resolve())
    for name, key, scale_all in (("06_ss_latent.safetensors", "shape", False),
                                 ("07_ss_decoder.safetensors", "occupancy_logits", True)):
        (dst / name).unlink()
        raw = bytearray((src / name).resolve().read_bytes())
        n = struct.unpack_from("<Q", raw, 0)[0]
        meta = json.loads(raw[8 : 8 + n])[key]
        begin, end = 8 + n + meta["data_offsets"][0], 8 + n + meta["data_offsets"][1]
        if scale_all:
            assert meta["dtype"] == "F32"
            for at in range(begin, end, 4):
                struct.pack_into("<f", raw, at, struct.unpack_from("<f", raw, at)[0] * (1.0 + delta))
        else:
            struct.pack_into("<f", raw, begin, struct.unpack_from("<f", raw, begin)[0] + delta)
        (dst / name).write_bytes(bytes(raw))


def _chunk(text):
    """The raw run's geometry (voxel counts, pose), its latents checksum and the texture's
    Gaussian count and SLAT checksum, for determinism."""
    if "=== Geometry" not in text:
        return []
    tail = text.split("=== Geometry")[-1]
    return [ln.strip() for ln in tail.splitlines()
            if re.match(r"\s+(voxels|rotation|translation|scale|latents checksum|gaussians|slat checksum)", ln)]


model_conformance._corrupt_copy = _corrupt_copy
model_conformance._chunk = _chunk


def _cases(golden, base_args, mutations=(), title=""):
    out = [{"name": f"{golden}{title} FP16", "golden": golden, "args": base_args},
           {"name": f"{golden}{title} FP32", "golden": golden, "args": base_args + ["--fp32"]}]
    for m in mutations:
        for precision, flag in (("FP16", []), ("FP32", ["--fp32"])):
            out.append({"name": f"{golden}{title} mutation {m} {precision} (must fail)", "golden": golden,
                        "args": base_args + flag + ["--perturb", m, "--fail-fast"], "expect": "fail"})
    return out


CONFIG = {
    "model": "sam3d_objects",
    "title": "SAM 3D Objects (geometry and texture)",
    "depends": ["models/experimental/sam3d_objects", "models/common.h", "vai", "external/eva"],
    "allowed_subdirs": ["groups", "bench"],
    "targets": ["demo-sam3d-objects", "sam3d-objects-run", "bench-sam3d-texture-ops"],
    "demo": "demo-sam3d-objects",
    # The determinism / finiteness run: the shoe case's inputs, no comparison.
    "raw_args": ["--case", "data/verify/conformance/sam3d_objects/shoe"],
    "corrupt_golden": "shoe",
    "corrupt_args": ["--geometry-only"],
    "references": [
        {"name": "shoe", "script": "sam3d-reference.py", "args": REF},
        {"name": "shoe", "script": "sam3d-reference.py", "args": REF_TEXTURE},
    ],
    # Geometry and texture verify separately (texture-only takes the golden voxels); the raw
    # determinism run above goes through both. dog, leash and blanket are held out (limits set
    # on shoe, checked on them).
    "cases": _cases("shoe", ["--geometry-only"], MUTATIONS, " geometry")
    + _cases("shoe", ["--texture-only"], TEXTURE_MUTATIONS, " texture")
    + [c for h in ("dog", "leash", "blanket") for c in _cases(h, ["--geometry-only"], (), " geometry")]
    + [c for h in ("dog", "leash", "blanket") for c in _cases(h, ["--texture-only"], (), " texture")],
}

if __name__ == "__main__":
    # The shared parity makes the corrupted copy only of a reference.safetensors case; this
    # case is the pipeline's stage dumps, so the copy is made here.
    if any(c in sys.argv[1:] for c in ("parity", "full")):
        gold = Path(__file__).resolve().parents[3] / "data" / "verify" / "conformance" / CONFIG["model"]
        src = gold / CONFIG["corrupt_golden"]
        if (src / "06_ss_latent.safetensors").exists():
            _corrupt_copy(src, gold / f"_corrupt-{CONFIG['corrupt_golden']}")
    sys.exit(main(CONFIG))
