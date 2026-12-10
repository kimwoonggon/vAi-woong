# Android GPUs: what broke on Samsung Xclipse and how it was fixed

SAM 3D Objects ran on the Android emulator with the same results as on the Mac. On a Samsung phone with an Xclipse GPU, the same build gave wrong objects, NaN, or a different object on every run. This page records each problem, how it was found, and how vAi works around it, so the next port to a phone starts from here.

## Why the emulator did not show it

The emulator draws with gfxstream: its Vulkan calls run on the Mac's GPU. It tests the Android build, the app and the memory limits, but not the phone's GPU driver. Every problem below is in the phone's driver, so a model that passes on the emulator still has to be checked on the phone.

## The problems and the fixes

| # | What was seen | Cause | Fix in vAi | Switch |
|---|---|---|---|---|
| 1 | Attention wrong in FP16, different every run (max error 1.2–2.1; FP32 fine) | Subgroup shuffle reductions (`subgroupShuffleXor`) in the scalar flash-attention kernel give wrong values | Samsung GPUs take the kernel's shared-memory reductions: exact (max error 1.9e-3) and 16x faster there | – |
| 2 | Objects wrong at random: whole tiles of an output corrupted, a different voxel count every run | Results are wrong when two or more nodes share a command buffer, even with a full ALL→ALL memory barrier between them (32, 4 and 2 nodes a buffer all failed) | `NeuralNet` records each node into a command buffer of its own and submits them in order (`NeuralNetConfig::nodesPerSubmit`, default 1 on Samsung). Same speed as 2 or 4 nodes a buffer | `VAI_NODES_PER_SUBMIT=n` |
| 3 | NaN in the flow transformer | `tanh` returns NaN for large arguments (the GELU-tanh MLP sees \|x\| near 500) | GELU-tanh clamps its argument to ±10, where `tanh` is already 1.0f (`vai/shaders/common/activation.h`) | – |
| 4 | FP16 results 10x less precise than on the Mac, all biased toward zero (bias ratio −0.95) | The driver rounds fp32 → fp16 conversions toward zero unless the shader asks for another mode | `PipelinePool` adds `RoundingModeRTE 16` to every shader's SPIR-V on Samsung (`vai/engine/spirv-rte.h`), the idea of llama.cpp's `rte.glsl` shaders. Attention mean error halves (1.06e-4 → 5.3e-5) | `VAI_RTE16=0/1` |
| 5 | The same seed gave a different object on the phone and on the Mac | `std::normal_distribution` is not specified exactly; macOS and Android libc++ draw different numbers | SAM 3D's noise comes from Box–Muller on `std::mt19937`, which is specified | – |
| 6 | The phone dropped off USB during a run | Destroying a net freed nothing: output tensors keep its buffer pool, and with it the weights, alive | A net is released with its pool trimmed, and loading is split so the next stage's weights arrive after the last stage's are gone. Peak 7.7 → 4.1 GB | – |

Other devices are unchanged by these fixes: 1, 2 and 4 apply on Samsung GPUs only (vendor ID), 3 and 5 change nothing where the driver and library were already right.

## The result

With all six fixes, on the phone in FP16:

- Two runs give an identical PLY (same MD5), and the object matches the Mac's (12,183 voxels against the Mac's 12,172).
- The FP16 geometry verify passes stage by stage at the Mac's precision.
- The app's settings take about 3–5 minutes, and the phone keeps at least 1.6 GB of memory free.

## Checking a new device

1. Attention alone: `bench-sam3d-objects attncheck` (FP16). The max error should be about 1e-3, and the same every run.
2. The whole model twice with the same seed (`sam3d-objects-run`): the two PLY files must be identical. A different result each run means a driver problem like 2.
3. Turn a fix off to see whether the device needs it: `VAI_RTE16=0`, `VAI_NODES_PER_SUBMIT=32`.
4. Watch `MemAvailable` (`/proc/meminfo`) during a run.

Run the phone in FP16. FP32 is for the Mac and the emulator.
