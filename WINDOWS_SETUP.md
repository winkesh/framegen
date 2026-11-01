# Moving framegen to Windows (Stage 4)

Games run on Windows, so the real-time part is a Windows app (Lossless-Scaling style), not a Linux Vulkan layer:

```
game window --(Windows.Graphics.Capture, stays on GPU)--> D3D11 texture
  --(CUDA/D3D11 interop)--> TensorRT flow net (1/4 res) --> fused_warp.cu --> generated frame
  --> borderless, topmost, click-through overlay window (flip-model swapchain), shows real + generated at 2x
```
No injection into the game, so anti-cheat safe; works for DX11/DX12/Vulkan/OpenGL (Minecraft too).
Cost: ~1 frame of extra latency (the middle frame needs the next real frame) + ~5 ms generation.

## Install (once)
1. NVIDIA driver (current Game Ready is fine).
2. Visual Studio 2022 Community, workload "Desktop development with C++" (MSVC + Windows SDK).
3. CUDA Toolkit 12.x for Windows (nvcc + cudart; `nvcc --version` must work in a "x64 Native Tools" prompt).
4. TensorRT **10.x** (10.16 tested) for Windows, zip matching the CUDA 12.x: unzip to `C:\TensorRT`, add
   `C:\TensorRT\lib` to PATH (`trtexec.exe` is in `C:\TensorRT\bin`). Not 11.x: 11 removed the classic `--fp16`
   flag, and its strongly typed fp16 gives NaN on our net (so does 10's; see `trt_fp16_debug.py`).
5. CMake (Visual Studio's bundled one is fine).
6. Optional, to run the Python checks there: Python 3.12 + `pip install torch --index-url https://download.pytorch.org/whl/cu128 opencv-python numpy`.

## Copy from Linux (`~/Desktop/project/framegen`)
- `flow_fp32_s0.25.onnx`: the network. ONNX is portable; TensorRT engines are NOT (rebuild below).
  If the game fine-tune (`ckpt_game/best.pt` on idi) wins, re-export the ONNX from it first with `trt_build.py`.
- `fused_warp.h`, `fused_warp.cu`: the CUDA tail, plain CUDA, compiles on Windows unchanged.
- `clips/*.mp4`: to re-verify the Windows engine frame by frame against Linux.

## First steps on Windows
1. Build the engine: fp32 ONNX + classic fp16 flag (TensorRT picks precision per layer):
   `trtexec --onnx=flow_fp32_s0.25.onnx --saveEngine=flow_fp16_s0.25.engine --fp16`
   Tested on Linux with TensorRT 10.16: flow net 2.07 ms (fp32 4.45), frames within 0.004 dB of fp32 on 564 real
   triplets (worst frame -0.18 dB). Do NOT use the strongly typed fp16 path (fp16 ONNX): NaN on ~11% of frames.
   Fallback if anything looks off: same command without `--fp16` (fp32, 4.87 ms with the tail).
2. Check it matches Linux on real frames before writing any app code (same check as `trt_build.py`).
3. Then the app, in order, each step measured before the next: capture -> show captured frames in the overlay
   (pass-through, measure added latency) -> add generation -> frame pacing (present generated frame halfway
   between real ones) -> scene-cut fallback (`is_cut()` in `demo.py`) -> hotkey on/off.
