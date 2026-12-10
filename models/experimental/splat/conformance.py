"""3D Gaussian splat renderer conformance: the vAi renderer against a PyTorch restatement of the
math (gsplat's conventions), vAi / EVA only.

    python models/experimental/splat/conformance.py static
    <reference env python> models/experimental/splat/conformance.py parity
    python models/experimental/splat/conformance.py stamp-check --rev HEAD

The renderer has no pretrained weights and no official checkpoint: its reference is
python/tests/splat_reference.py, which restates each kernel on the CPU in PyTorch (preprocess,
binning, the sorted pairs, the per-tile blend). parity runs python/tests/models/splat against it
(each node alone and the whole renderer on one Gaussian, a few overlapping and a random 10k cloud
from several orbit cameras, against fp32 and fp64, with the must-fail checks: back-to-front order,
no dilation, a quaternion read as (x, y, z, w), RGB read as SH, a 2-sigma box, no near cull, no
alpha clamp, no or too early a stop, an unstable or reversed sort, emission out of order), then
demo-splat twice on one synthetic cloud for bit-identical images on a Vulkan GPU.

Run parity with a python that has torch and pytest (the reference environment); the pyvai module
comes from build-py (built here first).
"""

import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "tests"))
import model_conformance  # noqa: E402
from model_conformance import main  # noqa: E402

CONFIG = {
    "model": "splat",
    "title": "3D Gaussian splat renderer",
    "depends": ["models/experimental/splat", "vai", "external/eva", "python/bindings/models/splat",
                "python/tests/models/splat", "python/tests/splat_reference.py"],
    "allowed_subdirs": ["groups"],
    "targets": ["demo-splat"],
    "demo": "demo-splat",
    "references": [],
    "cases": [],
}


def _parity(cfg, repo, build, allow_cpu=False):
    print(f"\n== parity: vAi {cfg['title']} against the PyTorch reference")
    ok, results = True, []

    pybuild = repo / "build-py"
    r = subprocess.run(["cmake", "--build", str(pybuild)], cwd=repo, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:] + r.stderr[-2000:])
        raise model_conformance.BuildError(f"the pyvai build ({pybuild}) failed")

    t0 = time.perf_counter()
    env = dict(os.environ, PYTHONPATH=str(pybuild / "python"))
    r = subprocess.run([sys.executable, "-m", "pytest", "python/tests/models/splat", "-q"],
                       cwd=repo, capture_output=True, text=True, env=env)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    good = r.returncode == 0 and " passed" in tail and "failed" not in tail
    ok &= model_conformance._say(good, f"stage and must-fail tests against the reference: {tail} "
                                       f"({time.perf_counter() - t0:.0f} s)")
    if not good:
        print(r.stdout[-3000:] + r.stderr[-1000:])
    results.append(dict(case="pytest python/tests/models/splat", ok=good, final=tail))

    # Determinism on the demo: one synthetic cloud, two runs, the same PNG bytes.
    digests, text = [], ""
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(2):
            out = Path(tmp) / f"run{i}"
            code, text = model_conformance._run_demo(
                cfg, repo, build, ["--synthetic", "100000", "--views", "4", "--size", "512", "--out", str(out)], None)
            pngs = sorted(out.glob("*.png"))
            digests.append(code == 0 and len(pngs) == 4 and
                           [hashlib.sha256(p.read_bytes()).hexdigest() for p in pngs])
    same = bool(digests[0]) and digests[0] == digests[1]
    ok &= model_conformance._say(same, "demo-splat, 100k synthetic Gaussians, 4 views, two runs: identical images")
    dev_ok, dev = model_conformance._device_ok(text, allow_cpu)
    ok &= model_conformance._say(dev_ok, f"ran on a Vulkan GPU: {dev}")
    results.append(dict(case="determinism", ok=same and dev_ok, device=dev))
    return ok, results


model_conformance.parity = _parity

if __name__ == "__main__":
    sys.exit(main(CONFIG))
