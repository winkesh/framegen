# framegen

Our own frame generation (frame interpolation) for an **RTX 3050 6GB Laptop GPU**. NVIDIA's DLSS frame generation
needs an RTX 40 card, so this builds the same idea from scratch: take two real game frames, predict the one in
between, and show it, doubling the frame rate.

**Where it stands (2026-12):** a working Windows app, **Framegen**. It captures any game window and shows 1–3
generated frames per real one (2x / 3x / 4x), e.g. a game capped at 30 fps shown at 120. On the RTX 3050 Laptop a
generated frame costs about 2.5–3 ms (a 1.4M-parameter flow network in TensorRT fp16 at 1/4 resolution, plus a CUDA
warp). Played for hours in COD, AC Black Flag Resynced and Cyberpunk 2077 at 30 → 120 fps, 27.8 ms from a real frame
to the screen, 71–74 °C with a GPU clock cap and no thermal throttling.

## Download

**[Framegen for Windows (latest release)](https://github.com/winkesh/framegen/releases/latest)**: unzip and run
`Framegen.exe`, then press Ctrl+Alt+F in a game. Needs an NVIDIA RTX 30/40/50 GPU, an NVIDIA driver from 580 on, and
the game in borderless 1920×1080. The README inside the zip covers fps caps, multipliers and the clock cap.

## How it works

```
frame A ─┐                                   ┌─ warp A by flow→A ─┐
         ├─ shrink to 1/4 ─ flow network ────┤                    ├─ blend by mask ─▶ middle frame
frame B ─┘   (480x272)      3 blocks,        └─ warp B by flow→B ─┘
                            coarse→fine        (full 1080p, one fused CUDA kernel)
```
- **Flow network** (`train.py: Net`): RIFE/IFNet-style, 3 blocks at scales 4, 2 and 1. Each block refines the flow
  (t→0, t→1) and a blend mask. It runs on frames shrunk to ¼: 16× fewer pixels, at about the same quality as
  full-resolution flow.
- **Fused tail** (`fused_warp.cu`): one kernel does the flow upsample, sigmoid mask, two backward warps and the
  blend at full resolution. That's 12× faster than the PyTorch version (0.50 ms against 6 ms).
- **Scene-cut fallback** (`demo.py: is_cut`): it shows the real frame when a motion jump coincides with a colour
  change. Fast camera turns don't trigger it.

## The steps, in order

Each stage had a numeric go/no-go gate. "idi" is the training box (RTX 5060 Ti 16GB); "laptop" is the RTX 3050.
Scripts run from the repo root.

### Stage 0–1: data + baselines (idi)
- Vimeo-90K triplets came from Hugging Face mirrors, because the MIT server returns 403:
  - test set: `paschalc24/vimeo-90k-test-full`;
  - training set: `bijinc/vimeo-90k-medium`, 25,656 triplets with no overlap with the test set.

  The parquet files were converted to the official `sequences/` + `tri_*list.txt` layout in `data/vimeo_triplet`.
- `python baseline_vimeo.py`: repeat-frame and 50/50 blend baselines.
- `python flow_vimeo.py`: DIS optical flow + warp (Stage 1).

| Vimeo-90K test (3,782) | PSNR |
|---|---|
| repeat frame | 22.79 dB |
| 50/50 blend | 25.61 dB |
| DIS + warp | 33.36 dB |
| **our net (Stage 2)** | **34.48 dB** |

### Stage 2: learned model (idi)
- `python train.py --chunk 20`: trains `Net` on Vimeo with L1 on every block's output, AdamW, cosine learning
  rate, bf16 and augmentation. 100 epochs at 69 s each; best 34.48 dB in `ckpt/best.pt`. It is resumable, aborts if
  the test score drops below blend, and `--width 2` gave no gain.

### Stage 2b: high-res + game motion (idi)
- Data:
  - X4K1000FPS from its Dropbox zip, as encoded mp4s;
  - 22 Valorant 1080p60 clips from Medal (`medal_fetch.sh` reads `urls_*.txt`).
- `python prep_hr.py`: builds `data/hr` (X4K 9-frame windows + Valorant triplets, with 5 whole clips held out).
- `python finetune.py --chunk 30`: trains in low-res-flow mode (flow at ¼ and ½) and writes `ckpt_hr/best.pt`.
- `python valorant_eval.py data/valorant`: showed that ¼-resolution flow costs about 0 dB.

### Stage 3: speed on the 3050 (laptop)
- `bench_local.py` / `bench_pipeline.py`: timing breakdown. The full-resolution tail was the bottleneck.
- `check_warp.py`: builds `fused_warp.cu`, checks it against PyTorch (max error 1.6e-4) and times it.
- `python trt_build.py fp32 0.25`: ONNX → TensorRT engine. **Every frame of `clips/*.mp4` is checked** against
  fp32 PyTorch (outputs pre-filled with NaN) before anything is timed.
- `python demo.py clip.mp4 0.25 [start_s] [dur_s]`: writes a 120fps video plus a ¼-speed side-by-side.

| 1080p, RTX 3050 Laptop | ms / generated frame |
|---|---|
| PyTorch eager fp16, full-res flow | 67.6 |
| PyTorch eager fp16, ¼-res flow | 10.8 |
| + fused CUDA tail | 5.7 |
| **TensorRT fp32 + fused tail** | **4.87** |
| TensorRT 10 fp16 (weakly typed) + tail | ~2.6 (net 2.07) |

### Stage 3b: real game footage (idi)
- Medal AAA clips (COD MW3, Cyberpunk, Forza): `medal_fetch.sh`, then `python aaa_scan.py data/aaa`, which reports
  resolution, fps, cuts and duplicate frames per clip, so edits get filtered out.
- YouTube "4K 60fps no commentary" gameplay: `yt_fetch.sh` for the test videos and `yt_fetch_train.sh` for the
  training videos. The training games don't overlap any test game. The fetchers skip titles that mention frame
  generation, because those frames are already AI-generated.
- Your own recordings: Minecraft with shaders (two clips).
- `python aaa_eval.py <scan.log> <ckpt> [max_cuts_per_min]`: blend vs DIS vs ours at ¼ and ½ on clean triplets
  (3 distinct frames, no cut). It also scores RIFE when given its `flownet.pkl`.

### Stage 3c: compare to RIFE 4.25 (idi + laptop)
- `rife.py`: our port of Practical-RIFE 4.25's IFNet (MIT). Its `flownet.pkl` loads strictly; the file isn't
  included here, download it from the Practical-RIFE README.

| Medal AAA (PSNR) | DIS | RIFE full-res | RIFE ¼ | **ours ¼** |
|---|---|---|---|---|
| COD MW3 | 30.02 | 30.25 | 29.42 | **30.25** |
| Cyberpunk | 30.84 | 31.55 | 29.71 | **31.15** |
| Forza | 31.42 | 31.68 | 30.32 | **31.71** |

Speed on the 3050: RIFE full-res 131 ms, ours ¼ 10.8 ms (eager). So copying RIFE's architecture or distilling from
it isn't worth it.

### Stage 3d: fine-tune on games (idi)
- `prep_games.py`: builds `game_train` (7 games) and `game_val` (2 videos, used only to pick the checkpoint).
- `run_game_ft.sh`: `finetune.py --init ckpt_hr/best.pt --games --test game_val`, then scores the old and new model.

| Held-out clip, flow @¼ | DIS | before | **after (`ckpt_game`)** |
|---|---|---|---|
| COD MW3 (Medal) | 30.02 | 30.22 | **30.23** |
| Cyberpunk (Medal) | 30.84 | 31.15 | **31.21** |
| Forza (Medal) | 31.42 | 31.70 | **31.73** |
| Elden Ring (YouTube) | 34.17 | 33.30 | **33.46** |
| Minecraft #1 (own) | 30.61 | 30.95 | **30.99** |
| Minecraft #2 (own) | 31.37 | 32.20 | **32.27** |

### Stage 3e: fp16 (laptop)
- `python trt_fp16_debug.py [parts|input|version]` bisects the fp16 TensorRT failure:
  - The **strongly typed** path (an fp16 ONNX file) gives NaN on about 11% of frames in both TensorRT 11.4 and
    10.16, once the finest block is included.
  - The **weakly typed** path (fp32 ONNX + the FP16 flag, TensorRT 10 only) gives 0 NaN and frames within 0.004 dB
    of fp32. Flow differences appear only in flat regions, where flow is ill-defined.
- Lesson: judge precision by frame PSNR against the real frame, not by the maximum flow difference.

### Stage 4: real-time app (Windows)
A capture + overlay app in the style of Lossless Scaling. It injects nothing into the game, so it is anti-cheat
safe, and works with any graphics API. Plan, installs and build order: [WINDOWS_SETUP.md](WINDOWS_SETUP.md).
Built in steps, each measured before the next:
- Windows.Graphics.Capture → our D3D11 textures read and written in place by CUDA → TensorRT flow net → warp kernel →
  a borderless, topmost, click-through overlay. Pass-through adds no measurable latency; the network runs at REALTIME
  GPU priority so it isn't queued behind the game.
- Faster nets: LeakyReLU (TensorRT fuses it; PReLU was 19% of the engine), 3/4 width, 4-conv blocks. The default
  "Cool" model is also trained to show a clean frame at scene cuts instead of a ghost (cuts 16 → 40 dB vs a clean frame).
- 3x / 4x from one network run (the t = ½ flow scaled to t = ¼, ¾), an automatic multiplier and standby, scene-cut and
  game-stall fallbacks, a static-HUD mask (still pixels are never warped: HUD regions 29.6 → 44.5 dB).
- A GPU clock cap while on (COD: 55 W / 87 °C throttling → 36 W / 75 °C), a clock test, power test, and a log of GPU,
  CPU, RAM and every game stall. App source: `app/`; portable package: `app/make_portable.ps1`.

## Files

| | |
|---|---|
| `train.py` | model (`Net`, `Block`, `warp`, `resize`), Vimeo dataset, Stage 2 training |
| `finetune.py` | high-res / game fine-tuning (`--games`, `--test`, `--floor`) |
| `fused_warp.{h,cu}`, `fused_warp_ext.cpp` | fused CUDA tail + torch binding (`.cpp` holds no CUDA) |
| `trt_build.py`, `trt_fp16_debug.py` | TensorRT engine build + per-frame verification, fp16 bisect |
| `demo.py` | 60→120fps video + side-by-side comparison, scene-cut fallback |
| `rife.py` | RIFE 4.25 port (comparison only) |
| `prep_hr.py`, `prep_games.py` | dataset builders |
| `baseline_vimeo.py`, `flow_vimeo.py`, `valorant_eval.py`, `aaa_scan.py`, `aaa_eval.py`, `cut_probe.py` | evaluation |
| `bench.py`, `bench_local.py`, `bench_pipeline.py`, `check_warp.py` | speed measurements |
| `medal_fetch.sh`, `yt_fetch.sh`, `yt_fetch_train.sh`, `run_game_ft.sh` | data download + the game fine-tune pipeline |
| `ckpt_game/best.pt` | current model (fine-tuned on games) |
| `flow_fp32_s0.25.onnx` | that model's flow network for TensorRT (portable; engines are not, so rebuild them per machine) |

Not in git (too big, or rebuildable): datasets, `*.engine`, `clips*/`, `out/`, older checkpoints, and the RIFE weights.

## Setup

- **Laptop (Linux):** Python 3.14 venv with `torch` (cu128), `tensorrt-cu12` (11.4, from `pypi.nvidia.com`), `onnx`,
  `onnxscript`, `opencv-python-headless`, `numpy` and `ninja`. To build the CUDA extension, nvcc 12.4 needs
  `-ccbin /usr/bin/g++-13`, plus `TORCH_CUDA_ARCH_LIST=8.6`. For TensorRT 10 (fp16), use a separate Python 3.12
  venv, since TensorRT 10 has no 3.14 bindings.
- **idi:** venv with `torch` (cu128), `opencv-python-headless`, `pyarrow`, `yt-dlp`. Run long jobs with `nohup` or
  tmux on idi itself.

Data used for personal, non-commercial research only.
