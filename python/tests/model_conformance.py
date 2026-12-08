"""Model conformance: is a vAi port the original model, and is it vAi alone?

Each model folder has a conformance.py that describes the model (its reference script,
inputs, demo cases) and calls main(). Commands:

  static       the port is built from vAi / EVA only: model C++ includes nothing but vai/,
               models/, eva and the standard library; no other ML runtime, GPU API or BLAS;
               no shaders or custom nodes of its own; no cooperative matrix; CMake links vAi
               alone. Reads the files from git at --rev (default: the working tree).
  reference    runs the ORIGINAL implementation (PyTorch, weights from Hugging Face at a
               pinned revision) and saves golden dumps into data/verify/conformance/<model>/.
               Needs the model's reference environment: --ref-python and --official.
  parity       builds the targets (stops on any build error), checks the binaries and SPIR-V
               are newer than their sources, then runs the demo on every golden case:
               per-stage --verify in FP16 and FP32, must-fail mutations, a runtime check that a
               Vulkan GPU (not a CPU driver) ran it, bit-identical reruns and finite outputs.
               When everything is as expected it writes a stamp for the current sources.
  full         static + reference + parity.
  stamp-check  static at --rev, and a passing parity stamp for exactly the sources at --rev.
               The pre-push hook runs this, so a port that changed since its last parity run
               cannot be pushed.

The stamp lives in the git directory (never committed): .git/vai-conformance/<model>.json.
Exit status: 0 all as expected, 1 a check failed, 2 the build guard stopped the run.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ----------------------------------------------------------------------------- helpers


def _git(repo, *args, check=True):
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def _repo_root(start):
    return Path(_git(start, "rev-parse", "--show-toplevel").strip())


def _say(ok, text):
    print(f"  [{'ok' if ok else 'FAIL'}] {text}", flush=True)
    return ok


# Standard and platform headers model code may include. Anything else must be vai/, models/
# or EVA.
STD_HEADERS = set(
    """algorithm any array atomic bit bitset cassert cctype cerrno cfloat charconv chrono cinttypes
    climits cmath compare concepts condition_variable cstddef cstdint cstdio cstdlib cstring ctime
    cwchar deque exception expected filesystem format fstream functional initializer_list iomanip
    ios iosfwd iostream istream iterator limits list map memory mutex new numbers numeric optional
    ostream print queue random ranges ratio regex set source_location span sstream stack
    stdexcept stop_token string string_view system_error thread tuple type_traits typeinfo
    unordered_map unordered_set utility valarray variant vector version""".split()
)
PLATFORM_HEADERS = {"windows.h", "psapi.h", "sys/resource.h"}  # peak-memory readout only

# Other inference runtimes, GPU APIs and math libraries: a port must not reach for any.
FORBIDDEN = re.compile(
    r"\b(torch|libtorch|aten|c10|onnx\w*|ggml\w*|llama|eigen|cblas|openblas|blas|lapack|mkl|"
    r"accelerate|cuda\w*|cudnn|cublas|hip|rocm|opencl|cl_mem|metal|mtl\w*|mps|opencv|cv::|"
    r"tensorflow|tflite|nnapi|coreml|openvino|tensorrt|vk[A-Z]\w*|VK_\w+|cooperative\w*|coopmat\w*)\b",
    re.IGNORECASE,
)
SHADER_EXT = {".comp", ".glsl", ".spv", ".hlsl", ".metal", ".cu", ".cl", ".wgsl"}


def _strip_cpp(text):
    """Comments and string literals out, so a word in prose doesn't count."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', text)


def _strip_cmake(text):
    return re.sub(r"#[^\n]*", " ", text)


class Files:
    """The model's files at a git revision, or in the working tree."""

    def __init__(self, repo, rel, rev=None):
        self.repo, self.rel, self.rev = repo, rel, rev

    def list(self):
        if self.rev:
            out = _git(self.repo, "ls-tree", "-r", "--name-only", self.rev, "--", self.rel)
            return [p for p in out.splitlines() if p]
        base = self.repo / self.rel
        ignored = set(
            _git(
                self.repo, "ls-files", "--others", "--ignored", "--exclude-standard", "--", self.rel
            ).splitlines()
        )
        return sorted(
            str(p.relative_to(self.repo))
            for p in base.rglob("*")
            if p.is_file()
            and str(p.relative_to(self.repo)) not in ignored
            and "__pycache__" not in p.parts
        )

    def read(self, path):
        if self.rev:
            return _git(self.repo, "show", f"{self.rev}:{path}")
        return (self.repo / path).read_text(errors="replace")


# ----------------------------------------------------------------------------- static


def static_check(cfg, repo, rev=None):
    print(f"\n== static: {cfg['title']} is built from vAi / EVA only ({rev or 'working tree'})")
    rel = f"models/experimental/{cfg['model']}"
    files = Files(repo, rel, rev)
    paths = files.list()
    ok = _say(bool(paths), f"{len(paths)} files in {rel}")
    allowed_dirs = set(cfg.get("allowed_subdirs", []))

    for p in paths:
        sub = Path(p).relative_to(rel)
        if Path(p).suffix in SHADER_EXT:
            ok &= _say(False, f"{p}: a shader of the model's own (custom kernels are not allowed)")
        if len(sub.parts) > 1 and sub.parts[0] not in allowed_dirs:
            ok &= _say(
                False, f"{p}: unexpected folder {sub.parts[0]}/ (allowed: {sorted(allowed_dirs)})"
            )
        if sub.parts[0] in ("nodes", "shaders"):
            ok &= _say(False, f"{p}: custom node/shader folder")

    cpp = [p for p in paths if Path(p).suffix in (".h", ".hpp", ".cpp")]
    own = set(paths)
    bad_inc, bad_tok = [], []
    for p in cpp:
        raw = files.read(p)
        for m in re.finditer(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', raw, flags=re.M):
            kind, name = m.groups()
            if kind == '"':
                local = str(Path(p).parent / name)  # the model's own files (net.h, groups/...)
                if local not in own and not (
                    name.startswith(("vai/", "models/")) or name.startswith("eva")
                ):
                    bad_inc.append(f'{p}: #include "{name}"')
            elif name not in STD_HEADERS and name not in PLATFORM_HEADERS:
                bad_inc.append(f"{p}: #include <{name}>")
        for line_no, line in enumerate(_strip_cpp(raw).splitlines(), 1):
            for m in FORBIDDEN.finditer(line):
                bad_tok.append(f"{p}:{line_no}: {m.group(0)}")
    ok &= _say(
        not bad_inc,
        f"C++ includes only vai/, models/, EVA and the standard library ({len(cpp)} files)",
    )
    for b in bad_inc[:20]:
        print(f"         {b}")
    ok &= _say(not bad_tok, "no other ML runtime, GPU API, BLAS or cooperative matrix in the C++")
    for b in bad_tok[:20]:
        print(f"         {b}")

    cmake = [p for p in paths if Path(p).name == "CMakeLists.txt"]
    bad_cmake = []
    for p in cmake:
        text = _strip_cmake(files.read(p))
        if re.search(
            r"\b(find_package|FetchContent|ExternalProject|add_subdirectory|find_library)\b", text
        ):
            bad_cmake.append(f"{p}: pulls in an outside dependency")
        for m in re.finditer(r"target_link_libraries\s*\(([^)]*)\)", text, flags=re.S):
            libs = [
                t for t in m.group(1).split()[1:] if t not in ("PRIVATE", "PUBLIC", "INTERFACE")
            ]
            extra = [
                lib for lib in libs if lib not in ("vAi", "psapi") and not lib.startswith("$<")
            ]
            if extra:
                bad_cmake.append(f"{p}: links {extra}")
    ok &= _say(
        bool(cmake) and not bad_cmake,
        "CMake links vAi alone (psapi on Windows for the memory readout)",
    )
    for b in bad_cmake:
        print(f"         {b}")

    net = [p for p in cpp if Path(p).name == "net.h" or Path(p).parent.name == "groups"]
    uses_nodes = any(re.search(r'#\s*include\s*"vai/(nodes|groups)/', files.read(p)) for p in net)
    ok &= _say(
        uses_nodes, "the network (net.h, groups/) is assembled from vai/nodes and vai/groups"
    )

    # The repo's convention: the model's top-level files carry the header, groups/ do not.
    top = [p for p in cpp if Path(p).parent == Path(rel)]
    header_missing = [p for p in top if "Written by" not in files.read(p)[:400]]
    ok &= _say(
        not header_missing,
        f"the model's top-level C++ files carry the contributor header ({len(top)})",
    )
    for b in header_missing:
        print(f"         {b}")
    return ok


# ----------------------------------------------------------------------------- build guard


class BuildError(RuntimeError):
    pass


def _newest(repo, rels, exts):
    best = (0.0, "")
    for rel in rels:
        p = repo / rel
        for f in [p] if p.is_file() else (p.rglob("*") if p.exists() else []):
            if f.is_file() and f.suffix in exts and "__pycache__" not in f.parts:
                if f.stat().st_mtime > best[0]:
                    best = (f.stat().st_mtime, str(f.relative_to(repo)))
    return best


def build_guard(cfg, repo, build):
    print(f"\n== build guard: {build}")
    r = subprocess.run(
        ["cmake", "--build", str(build), "--target", *cfg["targets"]],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise BuildError(f"build failed:\n{(r.stdout + r.stderr)[-3000:]}")
    _say(True, f"built {' '.join(cfg['targets'])}")
    src_m, src_f = _newest(repo, cfg["depends"], {".h", ".hpp", ".cpp"})
    for t in cfg["targets"]:
        b = _binary(build, t)
        if not b.exists():
            raise BuildError(f"{t}: binary missing")
        if b.stat().st_mtime < src_m:
            raise BuildError(f"{t} is older than {src_f}")
    shaders = repo / "vai" / "shaders"
    glsl = max((g.stat().st_mtime for g in shaders.rglob("*.glsl")), default=0.0)
    for comp in shaders.glob("*.comp"):
        spv = build / "shaders" / (comp.name + ".spv")
        if not spv.exists() or spv.stat().st_mtime < max(comp.stat().st_mtime, glsl):
            raise BuildError(f"{spv.name} is missing or older than its GLSL")
    _say(True, "binaries newer than their C++ sources, SPIR-V newer than its GLSL")


def _binary(build, target):
    for cand in (
        build / "bin" / target,
        build / "bin" / "Release" / f"{target}.exe",
        build / "bin" / f"{target}.exe",
    ):
        if cand.exists():
            return cand
    return build / "bin" / target


# ----------------------------------------------------------------------------- reference


def golden_root(repo, cfg):
    return repo / "data" / "verify" / "conformance" / cfg["model"]


def reference(cfg, repo, ref_python, official):
    print(f"\n== reference: the original {cfg['title']} in PyTorch, weights from Hugging Face")
    model_dir = repo / "models" / "experimental" / cfg["model"]
    ok = True
    for ref in cfg["references"]:
        out = golden_root(repo, cfg) / ref["name"]
        out.mkdir(parents=True, exist_ok=True)
        fmt = dict(official=official, out=out, repo=repo, model=model_dir)
        prep = ref.get("prepare_images")
        if prep:  # inputs as the robot client sends them, made with the reference env's PIL
            names = []
            for i, src in enumerate(prep["src"]):
                dst = out / "inputs" / f"in{i}.png"
                dst.parent.mkdir(exist_ok=True)
                code = (
                    "import sys; from PIL import Image, ImageOps; im = Image.open(sys.argv[1]).convert('RGB');"
                    f" im = ImageOps.mirror(im) if {bool(prep.get('mirror'))} else im;"
                    f" im.resize(({prep['size']}, {prep['size']}), Image.BICUBIC).save(sys.argv[2])"
                )
                subprocess.run([str(ref_python), "-c", code, str(repo / src), str(dst)], check=True)
                names.append(dst)
            fmt.update({f"in{i}": n for i, n in enumerate(names)})
        args = [a.format(**fmt) for a in ref["args"]]
        cmd = [str(ref_python), str(model_dir / ref["script"]), *args]
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=model_dir, capture_output=True, text=True)
        (out / "reference.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        ok &= _say(
            r.returncode == 0,
            f"{ref['name']}: {ref['script']} ({time.perf_counter() - t0:.0f} s) -> {out}",
        )
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-1500:])
    return ok


# ----------------------------------------------------------------------------- parity

GPU_SELECTED = re.compile(r"\[GPU (\d+)\] is Selected")
FINAL_ROW = re.compile(r"^\s*t\d+\s+(.*)$", re.M)


def _run_demo(cfg, repo, build, args, env):
    cmd = [str(_binary(build, cfg["demo"])), *args]
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, env=env)
    return r.returncode, r.stdout + r.stderr


def _device_ok(text, allow_cpu):
    m = GPU_SELECTED.search(text)
    if not m:
        return False, "no Vulkan device selected"
    line = next((ln for ln in text.splitlines() if f"[GPU {m.group(1)}] Device Name" in ln), "")
    kind = re.search(r"Device Type:\s*(.+?)\s*$", line)
    kind = kind.group(1) if kind else "?"
    name = re.search(r"Device Name:\s*(.+?)\s{2,}", line)
    name = name.group(1) if name else "?"
    is_gpu = "GPU" in kind and "CPU" not in kind
    return (is_gpu or allow_cpu), f"{name} ({kind})"


def _chunk(text):
    rows = (
        FINAL_ROW.findall(text.split("=== Action chunk")[-1]) if "=== Action chunk" in text else []
    )
    return [r.strip() for r in rows]


def _corrupt_copy(src, dst, delta=0.25):
    """A copy of a golden dump whose final actions are off by delta: --verify must fail on it.
    Plain safetensors editing (8-byte header length, JSON header, raw little-endian data)."""
    import shutil
    import struct

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)
    f = dst / "reference.safetensors"
    raw = bytearray(f.read_bytes())
    n = struct.unpack_from("<Q", raw, 0)[0]
    header = json.loads(raw[8 : 8 + n])
    hit = 0
    for key, meta in header.items():
        if key.startswith("actions") and isinstance(meta, dict) and meta.get("dtype") == "F32":
            at = 8 + n + meta["data_offsets"][0]
            struct.pack_into("<f", raw, at, struct.unpack_from("<f", raw, at)[0] + delta)
            hit += 1
    if not hit:
        raise RuntimeError(f"no F32 actions* tensor in {f}")
    f.write_bytes(bytes(raw))


def parity(cfg, repo, build, allow_cpu=False):
    print(f"\n== parity: vAi {cfg['title']} against the original, case by case")
    env = dict(os.environ)
    gold = golden_root(repo, cfg)
    ok, results = True, []
    cases = list(cfg["cases"])
    if cfg.get("corrupt_golden"):  # negative control on the comparison itself
        src = cfg["corrupt_golden"]
        if (gold / src / "reference.safetensors").exists():
            _corrupt_copy(gold / src, gold / f"_corrupt-{src}")
        cases.append(
            {
                "name": f"corrupted golden {src}, actions +0.25 (must fail)",
                "golden": f"_corrupt-{src}",
                "args": cfg.get("corrupt_args", []),
                "expect": "fail",
            }
        )
    for case in cases:
        golden = gold / case["golden"]
        if not (golden / "reference.safetensors").exists() and not any(
            golden.glob("*.safetensors")
        ):
            ok &= _say(
                False, f"{case['name']}: no golden dump at {golden} (run the reference command)"
            )
            results.append(dict(case=case["name"], ok=False, why="missing golden"))
            continue
        args = ["--verify", str(golden), *case.get("args", [])]
        t0 = time.perf_counter()
        code, text = _run_demo(cfg, repo, build, args, env)
        wall = time.perf_counter() - t0
        passed = code == 0 and "Verification PASSED" in text
        expect_pass = case.get("expect", "pass") == "pass"
        dev_ok, dev = _device_ok(text, allow_cpu)
        good = (passed == expect_pass) and dev_ok
        checks = [ln.strip() for ln in text.splitlines() if re.search(r"\[\s*(ok|FAIL)\s*\]", ln)]
        finals = [ln for ln in checks if re.search(r"robot actions|chunk|actions", ln, re.I)]
        last = re.sub(r"\s{2,}", "  ", (finals or checks or [""])[-1])
        ok &= _say(
            good,
            f"{case['name']}: {'PASSED' if passed else 'FAILED'} (expected {'pass' if expect_pass else 'fail'}) on {dev}, {wall:.0f} s  {last}",
        )
        results.append(
            dict(
                case=case["name"],
                ok=good,
                passed=passed,
                expect=case.get("expect", "pass"),
                device=dev,
                wall=wall,
                final=last,
            )
        )

    # Determinism and finiteness on the raw-input path (no reference): two runs, same bits.
    runs = [_run_demo(cfg, repo, build, cfg.get("raw_args", []), env) for _ in range(2)]
    chunks = [_chunk(t) for _, t in runs]
    same = runs[0][0] == 0 and runs[1][0] == 0 and chunks[0] and chunks[0] == chunks[1]
    ok &= _say(same, f"raw input, two runs: bit-identical action chunk ({len(chunks[0])} rows)")
    finite = bool(chunks[0]) and not any(re.search(r"nan|inf", r, re.I) for r in chunks[0])
    ok &= _say(finite, "raw input: every action finite")
    dev_ok, dev = _device_ok(runs[0][1], allow_cpu)
    ok &= _say(dev_ok, f"ran on a Vulkan GPU: {dev}")
    results.append(dict(case="determinism", ok=same and finite and dev_ok, device=dev))

    for unit in cfg.get("unit_tests", []):
        data = Path(unit["data"].format(repo=repo)).expanduser()
        if not data.exists():
            _say(True, f"{unit['name']}: skipped, no data at {data} ({unit.get('make', '')})")
            continue
        r = subprocess.run(
            [str(_binary(build, unit["target"])), *unit.get("args", []), str(data)],
            cwd=repo,
            capture_output=True,
            text=True,
        )
        good = r.returncode == 0 and "PASSED" in (r.stdout + r.stderr)
        ok &= _say(good, f"{unit['name']}: {'PASSED' if good else 'FAILED'}")
        results.append(dict(case=unit["name"], ok=good))
    return ok, results


# ----------------------------------------------------------------------------- stamp


def _source_ids(repo, cfg, rev):
    """Git object ids of everything the result depends on, at a revision."""
    ids = {}
    for rel in cfg["depends"]:
        out = _git(repo, "rev-parse", f"{rev}:{rel}", check=False).strip()
        ids[rel] = out or "missing"
    return ids


def _stamp_path(repo, cfg):
    common = Path(_git(repo, "rev-parse", "--git-common-dir").strip())
    common = common if common.is_absolute() else repo / common
    return common / "vai-conformance" / f"{cfg['model']}.json"


def write_stamp(repo, cfg, results):
    dirty = _git(repo, "status", "--porcelain", "--", *cfg["depends"]).strip()
    p = _stamp_path(repo, cfg)
    if dirty:
        print(
            f"\n  stamp not written: uncommitted changes in {cfg['depends']} (commit, then rerun parity)"
        )
        return False
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            dict(
                model=cfg["model"],
                when=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                head=_git(repo, "rev-parse", "HEAD").strip(),
                sources=_source_ids(repo, cfg, "HEAD"),
                results=results,
            ),
            indent=1,
        )
    )
    print(f"\n  stamp written: {p}")
    return True


def stamp_check(repo, cfg, rev):
    ok = static_check(cfg, repo, rev)
    print(f"\n== stamp: parity for the exact sources at {rev}")
    p = _stamp_path(repo, cfg)
    if not p.exists():
        return _say(
            False,
            f"no parity stamp ({p}); run: python models/experimental/{cfg['model']}/conformance.py parity",
        )
    stamp = json.loads(p.read_text())
    now = _source_ids(repo, cfg, rev)
    changed = [k for k, v in now.items() if stamp["sources"].get(k) != v]
    ok &= _say(
        not changed,
        f"sources unchanged since the stamp of {stamp['when']}"
        + (f" (changed: {changed})" if changed else ""),
    )
    ok &= _say(
        all(r["ok"] for r in stamp["results"]),
        f"stamped run: {sum(r['ok'] for r in stamp['results'])}/{len(stamp['results'])} cases as expected",
    )
    return ok


# ----------------------------------------------------------------------------- main


def main(cfg):
    here = Path(sys.modules["__main__"].__file__).resolve().parent
    repo = _repo_root(here)
    ap = argparse.ArgumentParser(
        description=f"{cfg['title']}: conformance with the original model, vAi / EVA only"
    )
    ap.add_argument("command", choices=["static", "reference", "parity", "full", "stamp-check"])
    ap.add_argument(
        "--rev", help="git revision for static / stamp-check (default: working tree / HEAD)"
    )
    ap.add_argument("--build", type=Path, default=repo / "build-release")
    ap.add_argument(
        "--ref-python",
        type=Path,
        help="python of the reference environment (see the reference script)",
    )
    ap.add_argument(
        "--official", type=Path, help="checkout of the official code, for the reference script"
    )
    ap.add_argument(
        "--allow-cpu-device",
        action="store_true",
        help="accept a CPU Vulkan driver (lavapipe) for parity",
    )
    a = ap.parse_args()
    a.ref_python = (
        a.ref_python and a.ref_python.absolute()
    )  # the reference runs in the model folder
    a.official = a.official and a.official.resolve()

    try:
        if a.command == "static":
            ok = static_check(cfg, repo, a.rev)
        elif a.command == "stamp-check":
            ok = stamp_check(repo, cfg, a.rev or "HEAD")
        else:
            ok = True
            if a.command == "full":
                ok &= static_check(cfg, repo)
            if a.command in ("reference", "full"):
                needs_official = any(
                    "{official}" in x for r in cfg["references"] for x in r["args"]
                )
                if not a.ref_python or (needs_official and not a.official):
                    ap.error(
                        "reference needs --ref-python"
                        + (" and --official" if needs_official else "")
                    )
                ok &= reference(cfg, repo, a.ref_python, a.official)
            if a.command in ("parity", "full"):
                build_guard(cfg, repo, a.build)
                good, results = parity(cfg, repo, a.build, a.allow_cpu_device)
                ok &= good
                if ok:
                    write_stamp(repo, cfg, results)
    except BuildError as e:
        print(f"\nBUILD GUARD: {e}")
        return 2
    print(f"\n{cfg['title']} conformance: {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1
