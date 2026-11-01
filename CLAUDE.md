# framegen: context for Claude Code

Read `README.md` (every stage done so far, with results) and `WINDOWS_SETUP.md` (the Stage 4 plan) before doing anything.

## What this is
The user's own frame generation for their **RTX 3050 6GB Laptop GPU** (NVIDIA frame gen needs RTX 40). The model is
done and verified on Linux. **Current stage: Stage 4, a Windows capture + overlay app** (Lossless Scaling style).
The user plays all games on Windows; Linux on the same laptop (dual boot) was the dev and test side, and "idi" is a
remote Linux training box (RTX 5060 Ti).

## Decisions already made (don't re-litigate)
- **Capture app only**: Windows.Graphics.Capture → CUDA/D3D11 interop → TensorRT flow net (¼-res) → `fused_warp.cu`
  → borderless, topmost, click-through overlay that presents real + generated frames at 2×. No DLL injection or
  engine motion vectors: that's anti-cheat risk and per-game work, and FSR 3 frame gen already covers engine-data games.
- **Flow at ¼ resolution** (performance mode). ½ was measured at 17 ms on the 3050, so it was dropped.
- **TensorRT 10.x with `--fp16` from the fp32 ONNX** (`flow_fp32_s0.25.onnx`): weakly typed, net 2.07 ms, frames
  within 0.004 dB of fp32. NOT TensorRT 11 (no `--fp16` flag), and NOT a strongly typed fp16 ONNX (NaN on ~11% of
  real frames). Fallback: fp32 (4.87 ms total).
- The model is `ckpt_game/best.pt` (game fine-tune). RIFE was compared and not adopted (our ¼ model ≈ full-res RIFE).

## How the user wants work done
- **Staged with numeric gates.** Build one step, measure it, and only then go to the next. App build order: capture →
  pass-through overlay (measure added latency) → add generation → frame pacing → scene-cut fallback → hotkey.
- **Measure, don't eyeball.** Every claim needs a number (ms, dB, frames).
- **Verify on EVERY frame of real clips, never one synthetic pair.** A synthetic test once hid a broken fp16 engine
  (black boxes in the demo). Judge precision by frame PSNR against the real middle frame, not by max flow difference.
  Pre-fill outputs with NaN when testing an engine.
- **HARD rule: no CUDA in `.cpp` files.** Use a header + `.cu` pair (like `fused_warp.h` / `fused_warp.cu`);
  `.cpp` only includes the header.
- Keep code minimal (no speculative abstractions). The user asked Claude to write the code for this project.
- Be direct and encouraging. The user dislikes pessimism and long waits without updates; give time estimates.

## Gotchas learned
- A TensorRT engine is per GPU, OS and version: rebuild it on Windows from the ONNX, then re-verify against PyTorch on real clips.
- Interpolation adds about 1 frame of latency (the middle frame needs the next real frame) plus generation time.
  That's fine for AAA single-player, bad for competitive shooters.
- The HUD is baked into captured frames and can wobble. Scene cuts: `demo.py: is_cut()` (motion jump AND HSV
  histogram correlation < 0.5) is the reference rule.
- Test clips (`clips/*.mp4`, `clips_games/`) are not in git: copy them over from the Linux side or a USB stick.
