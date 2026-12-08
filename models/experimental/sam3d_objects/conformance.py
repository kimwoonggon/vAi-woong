"""SAM 3D Objects conformance (geometry stage): the vAi port against Meta's official pipeline,
vAi / EVA only.

    python models/experimental/sam3d_objects/conformance.py static
    python models/experimental/sam3d_objects/conformance.py reference --ref-python <venv>/bin/python \
        --official <sam-3d-objects checkout>
    python models/experimental/sam3d_objects/conformance.py parity
    python models/experimental/sam3d_objects/conformance.py stamp-check --rev HEAD

A case folder data/verify/conformance/sam3d_objects/<case>/ holds the official pipeline's stage
dumps of one object (FP32 on the CPU, the flow's noise injected; 00_input .. 08_pose, from the
inference harness that wraps InferencePipelinePointMap) and, under ref/, sam3d-reference.py's
finer dumps from the same official modules (DINOv2 tokens and blocks, the groups before the
idx embedding, single flow evaluations cond / zero-condition, MoT block states, the decoder's
first layers). reference regenerates ref/ (needs the official code: --official, the dinov2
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

# Must fail: DINOv2 without LayerScale, idx_emb crop / full swapped, the shape and pose streams'
# self-attention weights swapped, the shape stream attending the pose tokens, CFG as w vc - (w - 1) vu,
# no time rescale (rescale_t 1), t unscaled (not x 1000), (sin, cos) timestep features, the
# pixel shuffle's sub-position axes reversed.
MUTATIONS = ["no-layerscale", "idx-swap", "swap-streams", "unprotect", "cfg", "rescale",
             "time-scale", "temb-order", "shuffle-axes"]


def _corrupt_copy(src, dst, delta=0.25):
    """A copy of a case whose golden final shape latent (06) is off by delta in its first value
    and whose golden occupancy logits (07) are off by 16 x delta in their first value: --verify
    must fail in either precision. The other dumps stay links to the originals."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in src.iterdir():
        (dst / f.name).symlink_to(f.resolve())
    for name, key, d in (("06_ss_latent.safetensors", "shape", delta),
                         ("07_ss_decoder.safetensors", "occupancy_logits", 16 * delta)):
        (dst / name).unlink()
        raw = bytearray((src / name).resolve().read_bytes())
        n = struct.unpack_from("<Q", raw, 0)[0]
        meta = json.loads(raw[8 : 8 + n])[key]
        at = 8 + n + meta["data_offsets"][0]
        struct.pack_into("<f", raw, at, struct.unpack_from("<f", raw, at)[0] + d)
        (dst / name).write_bytes(bytes(raw))


def _chunk(text):
    """The raw run's geometry (voxel counts, pose) and its latents checksum, for determinism."""
    if "=== Geometry" not in text:
        return []
    tail = text.split("=== Geometry")[-1]
    return [ln.strip() for ln in tail.splitlines()
            if re.match(r"\s+(voxels|rotation|translation|scale|latents checksum)", ln)]


model_conformance._corrupt_copy = _corrupt_copy
model_conformance._chunk = _chunk


def _cases(golden, base_args, mutations=()):
    out = [{"name": f"{golden} FP16", "golden": golden, "args": base_args},
           {"name": f"{golden} FP32", "golden": golden, "args": base_args + ["--fp32"]}]
    for m in mutations:
        for precision, flag in (("FP16", []), ("FP32", ["--fp32"])):
            out.append({"name": f"{golden} mutation {m} {precision} (must fail)", "golden": golden,
                        "args": base_args + flag + ["--perturb", m, "--fail-fast"], "expect": "fail"})
    return out


CONFIG = {
    "model": "sam3d_objects",
    "title": "SAM 3D Objects (geometry)",
    "depends": ["models/experimental/sam3d_objects", "models/common.h", "vai", "external/eva"],
    "allowed_subdirs": ["groups"],
    "targets": ["demo-sam3d-objects"],
    "demo": "demo-sam3d-objects",
    # The determinism / finiteness run: the shoe case's inputs, no comparison.
    "raw_args": ["--case", "data/verify/conformance/sam3d_objects/shoe"],
    "corrupt_golden": "shoe",
    "references": [
        {"name": "shoe", "script": "sam3d-reference.py", "args": REF},
    ],
    "cases": _cases("shoe", [], MUTATIONS),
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
