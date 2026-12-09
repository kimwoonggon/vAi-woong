"""The SS flow's matmuls and attentions in PyTorch, at the shapes bench-sam3d-objects micro uses.

python -I models/experimental/sam3d_objects/bench/torch-ops.py [--device cpu|mps] [--dtype fp32|fp16] [--threads N] [--repeats N]
Prints min / median ms and TFLOP/s per op (CPU: Accelerate / AMX via torch; MPS: Metal).
"""
import argparse
import time

import torch
import torch.nn.functional as F

LINEARS = [("qkv", 4096, 1024, 3072), ("out/crossQ", 4096, 1024, 1024), ("fc1", 4096, 1024, 4096),
           ("fc2", 4096, 4096, 1024), ("pose fc1", 4, 1024, 4096), ("adaLN", 1, 1024, 147456),
           ("square4k", 4096, 4096, 4096)]
ATTNS = [("self", 4096, 4100), ("cross", 4096, 7528), ("pose self", 4, 4100), ("pose cross", 4, 7528)]


def timeit(fn, dev, repeats):
    fn()
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)
    sync()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[0], ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dt = torch.float16 if a.dtype == "fp16" else torch.float32
    dev = a.device
    print(f"torch {torch.__version__} device {dev} dtype {a.dtype} threads {torch.get_num_threads()}")
    with torch.no_grad():
        for name, m, k, n in LINEARS:
            x = torch.randn(m, k, dtype=dt, device=dev)
            w = torch.randn(n, k, dtype=dt, device=dev) * 0.02
            b = torch.randn(n, dtype=dt, device=dev)
            mn, md = timeit(lambda: F.linear(x, w, b), dev, a.repeats)
            print(f"linear {name:12s} M={m:<5d} K={k:<5d} N={n:<6d} min {mn:9.3f} med {md:9.3f} ms  "
                  f"{2 * m * k * n / mn / 1e9:6.2f} TFLOP/s")
        for name, tq, tk in ATTNS:
            q = torch.randn(1, 16, tq, 64, dtype=dt, device=dev)
            kk = torch.randn(1, 16, tk, 64, dtype=dt, device=dev)
            v = torch.randn(1, 16, tk, 64, dtype=dt, device=dev)
            mn, md = timeit(lambda: F.scaled_dot_product_attention(q, kk, v), dev, a.repeats)
            print(f"attention {name:10s} Tq={tq:<5d} Tk={tk:<5d} min {mn:9.3f} med {md:9.3f} ms  "
                  f"{4 * 16 * tq * tk * 64 / mn / 1e9:6.2f} TFLOP/s")


if __name__ == "__main__":
    main()
