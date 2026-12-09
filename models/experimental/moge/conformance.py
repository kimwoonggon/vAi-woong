"""MoGe v1 ViT-L conformance, and SAM 3D Objects' front end built on it: the vAi port against the
original model and Meta's pipeline, vAi / EVA only.

    python models/experimental/moge/conformance.py static
    python models/experimental/moge/conformance.py reference --ref-python <venv>/bin/python \
        --official <sam-3d-objects checkout>
    python models/experimental/moge/conformance.py parity
    python models/experimental/moge/conformance.py stamp-check --rev HEAD

A case folder data/verify/conformance/moge/<case>/ holds the official SAM 3D Objects pipeline's dumps
of one object (00_input, 01_pointmap, 02_ss_input, 02_slat_input: FP32 on the CPU, MoGe with
use_fp16=False) and, under ref/, moge-reference.py's finer dumps from the original MoGe (moge 1.0.0 at
a8c37341: resizes, DINOv2 blocks and taps, the head's stages, focal / shift, the masked points) and
preprocess-reference.py's (compute_pointmap's external-pointmap intrinsics, from the official code).
reference regenerates ref/ (the moge package and Ruicheng/moge-vitl's model.pt in the reference env;
the official checkout for preprocess-reference.py). parity runs demo-moge --verify and
demo-sam3d-preprocess --verify in FP16 and FP32, the must-fail mutations of both, a corrupted golden,
and the determinism and device checks.

The shared checker drives one demo; this file runs the front end's cases after it with the same
rules, and swaps in MoGe's corrupted-golden and determinism hooks without changing the shared module.
"""

import json
import re
import shutil
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "tests"))
import model_conformance  # noqa: E402
from model_conformance import main  # noqa: E402

CASES = ["shoe", "dog", "leash", "blanket"]   # shoe: development; the rest held out (one image, three masks)
# MoGe only (no pipeline dumps): a second held-out image, 1600 x 898 (another aspect and patch grid),
# notebook/images/human_object/image.png of the official checkout with its mask 0.png as alpha; its
# 00_input is made by the reference step (moge-reference.py --image / --mask).
MOGE_ONLY = ["human_object"]

# Must fail (demo-moge): DINOv2 without LayerScale, the transposed conv's sub-positions swapped, the
# head on blocks 19..22, pos_embed resized without DINOv2's + 0.1 offset, the input resizes without
# antialiasing, the head's uv at aspect 1, the mask thresholded after a sigmoid, the shift solved to
# convergence (not MINPACK's ftol 1e-3 path).
MUTATIONS = ["no-layerscale", "shuffle-axes", "taps", "pos-offset", "no-antialias", "uv-square"]
# On human_object: shoe's mask is all on and its LM fit stops within ftol either way, so these two
# faults cannot show there.
MUTATIONS_HUMAN = ["sigmoid-mask", "tight-solve"]
# Must fail (demo-sam3d-preprocess): the crop box one pixel off, the masks resized bilinear, the scale
# from the object instead of the scene, MoGe's axes not flipped (on shoe); the crop's outside read as
# NaN (on dog: shoe's crop box lies inside the image, so that fault cannot show there).
PRE_MUTATIONS = ["bbox-off-by-one", "bilinear-mask", "object-scale", "no-axis-flip"]
PRE_MUTATIONS_DOG = ["crop-pad-nan"]
REF = [
    {"name": c, "script": "moge-reference.py", "args": ["--case", "{out}", "--out", "{out}/ref"]} for c in CASES
] + [
    {"name": "human_object", "script": "moge-reference.py",
     "args": ["--image", "{official}/notebook/images/human_object/image.png",
              "--mask", "{official}/notebook/images/human_object/0.png", "--case", "{out}", "--out", "{out}/ref"]}
] + [
    {"name": c, "script": "../sam3d_objects/preprocess-reference.py",
     "args": ["--official", "{official}", "--case", "{out}", "--out", "{out}/ref"]} for c in CASES
]


def _corrupt_copy(src, dst, delta=0.25):
    """A copy of a case whose reference shift (ref/ref_moge) is off by delta: --verify must fail
    in either precision. The other files stay links to the originals."""
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "ref").mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file():
            (dst / f.name).symlink_to(f.resolve())
    for f in (src / "ref").iterdir():
        if f.name != "ref_moge.safetensors":
            (dst / "ref" / f.name).symlink_to(f.resolve())
    raw = bytearray((src / "ref" / "ref_moge.safetensors").read_bytes())
    n = struct.unpack_from("<Q", raw, 0)[0]
    at = 8 + n + json.loads(raw[8 : 8 + n])["shift"]["data_offsets"][0]
    struct.pack_into("<f", raw, at, struct.unpack_from("<f", raw, at)[0] + delta)
    (dst / "ref" / "ref_moge.safetensors").write_bytes(bytes(raw))


def _chunk(text):
    """The raw run's pointmap summary (mask count, focal, shift, intrinsics), for determinism."""
    if "=== Pointmap" not in text:
        return []
    tail = text.split("=== Pointmap")[-1]
    rows = [ln.strip() for ln in tail.splitlines() if re.match(r"\s+(mask|focal|intrinsics)", ln)]
    return [re.sub(r"\(LM info.*?\)", "", r) for r in rows]   # "info" is not an inf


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
    "model": "moge",
    "title": "MoGe v1 ViT-L (+ SAM 3D Objects' front end)",
    "depends": ["models/experimental/moge", "models/experimental/sam3d_objects/preprocess.h",
                "models/experimental/sam3d_objects/preprocess-demo.cpp", "models/common.h", "vai", "external/eva"],
    "allowed_subdirs": [],
    "targets": ["demo-moge", "demo-sam3d-preprocess"],
    "demo": "demo-moge",
    "raw_args": ["--case", "data/verify/conformance/moge/shoe"],
    "corrupt_golden": "shoe",
    "references": REF,
    "cases": _cases("shoe", [], MUTATIONS) + [c for name in CASES[1:] for c in _cases(name, [])]
    + _cases("human_object", [], MUTATIONS_HUMAN),
}

# The front end (demo-sam3d-preprocess) on every case, and its must-fail mutations on shoe.
PRE_CASES = [c for name in CASES for c in _cases(name, [], {"shoe": PRE_MUTATIONS, "dog": PRE_MUTATIONS_DOG}.get(name, ()))]


def _parity_with_front_end(cfg, repo, build, allow_cpu=False):
    ok, results = _shared_parity(cfg, repo, build, allow_cpu)
    print(f"\n== parity: vAi's SAM 3D Objects front end (demo-sam3d-preprocess) against the pipeline's dumps")
    gold = model_conformance.golden_root(repo, cfg)
    pre = dict(cfg, demo="demo-sam3d-preprocess")
    for case in PRE_CASES:
        t0 = time.perf_counter()
        code, text = model_conformance._run_demo(pre, repo, build, ["--verify", str(gold / case["golden"]), *case["args"]], None)
        passed = code == 0 and "Verification PASSED" in text
        expect_pass = case.get("expect", "pass") == "pass"
        dev_ok, dev = model_conformance._device_ok(text, allow_cpu)
        if not expect_pass and not passed and "no Vulkan device" in dev:
            dev_ok, dev = True, "host (a host-stage fault stops before the GPU)"
        good = passed == expect_pass and dev_ok
        checks = [ln.strip() for ln in text.splitlines() if re.search(r"\[\s*(ok|FAIL)\s*\]", ln)]
        last = re.sub(r"\s{2,}", "  ", (checks or [""])[-1])
        ok &= model_conformance._say(good, f"front end {case['name']}: {'PASSED' if passed else 'FAILED'} (expected "
                                           f"{'pass' if expect_pass else 'fail'}) on {dev}, {time.perf_counter() - t0:.0f} s  {last}")
        results.append(dict(case="front end " + case["name"], ok=good, passed=passed, expect=case.get("expect", "pass"), device=dev))
    return ok, results


_shared_parity = model_conformance.parity
model_conformance.parity = _parity_with_front_end

if __name__ == "__main__":
    # The shared parity makes the corrupted copy only of a reference.safetensors case; this case is
    # the pipeline's dumps with ref/, so the copy is made here.
    if any(c in sys.argv[1:] for c in ("parity", "full")):
        gold = Path(__file__).resolve().parents[3] / "data" / "verify" / "conformance" / CONFIG["model"]
        src = gold / CONFIG["corrupt_golden"]
        if (src / "ref" / "ref_moge.safetensors").exists():
            _corrupt_copy(src, gold / f"_corrupt-{CONFIG['corrupt_golden']}")
    sys.exit(main(CONFIG))
