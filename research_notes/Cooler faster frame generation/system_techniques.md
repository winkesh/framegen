# System-level techniques for cheaper, cooler, low-latency capture-based frame generation

Scope: how Lossless Scaling (LSFG), AMD AFMF / FSR 3 FG, NVIDIA Smooth Motion / DLSS 4 FG keep GPU cost, heat and latency
down, and which of those system-level tricks a hobby Windows capture + overlay app (RTX 3050 6GB Laptop, Optimus, Intel iGPU
drives the 144 Hz panel) can copy. Research date: November 2026. Most LSFG numbers are developer changelog or community
reports, not independent lab tests; this is flagged below.

## 1. Lossless Scaling (LSFG 2 / 3 / 3.1): how it runs, settings that cut cost, measured overhead

### Takeaway
LSFG's main cost levers are (a) a cheaper network per version (LSFG 3: about 40% less GPU load than LSFG 2 at X2), (b) a
"Performance Mode" (up to 2x less load), (c) "Flow Scale", which lowers the resolution/density of motion estimation, and
(d) moving generation onto a second GPU, including an iGPU. Latency is managed with a capture "Queue Target" (0 = always
newest frame, lowest latency). No rigorous public power/heat benchmark exists; the best data points are forum anecdotes.

### Cited Findings
- LSFG 3 (released January 10, 2025) reduced GPU load by about 40% in X2 mode versus LSFG 2 non-performance mode, and by over 45% for multipliers above X2 (developer changelog, as quoted in search results) — [Steam news / LS](https://steamcommunity.com/app/993090/allnews/); [VideoCardz](https://videocardz.com/newz/lossless-scaling-3-released-with-frame-generation-up-to-x20-no-shrooms-required)
- LSFG 3.1 (June 2025) added Performance Mode: "up to 2x GPU load reduction, depending on hardware and settings, with a slight reduction in image quality" (developer changelog, via search summary) — [Steam news / LS](https://steamcommunity.com/app/993090/allnews/)
- LSFG 3.1 renamed "Resolution Scale" to "Flow Scale"; the developer's guidance is 75% for 1440p and 50% for 4K (search summary of developer text; the developer page losslessscaling.com/lsfg-3 returned HTTP 403 for direct fetch) — [LSFG 3 page](https://losslessscaling.com/lsfg-3/)
- Community docs: flow scale sets how densely motion vectors are sampled (value 100 = 4x4-pixel patches); lower = larger patches, fewer vectors, cheaper, handles large motion well, worse on fine detail; it does not change output resolution — [LS community docs: Flow Scale](https://sageinfinity.github.io/docs/FAQ/flowscale)
- Common community rule: if base FPS drops when LSFG is on, turn on Performance Mode and use flow scale 50-75%; if base FPS holds, Performance Mode off and flow scale 75-100% (community guide, not official) — [Steam guide](https://steamcommunity.com/sharedfiles/filedetails/?id=3622439320); [Search For Loot](https://searchforloot.com/lossless-scaling-best-settings/)
- LSFG 3 disables frame generation when base framerate drops below 10 FPS, to avoid artifacts on loading screens and to cut unneeded GPU load with Adaptive FG — [Steam news / LS](https://steamcommunity.com/app/993090/allnews/); [Techenclave on LS 3.1](https://techenclave.com/t/lossless-scaling-3-1-adds-adaptive-frame-generation/273906)
- Queue Target (added with Adaptive FG in 3.1 because the capture engine was reworked): 0 = unbuffered, always uses the most recent captured frame, lowest latency, but may suffer under high GPU load or uncapped base fps; 1 (default) = buffered queue of one frame, "maintains low latency while better handling variations in capture performance"; 2 = queue of two, for uncapped/unstable base fps and high GPU load, higher latency — [Wccftech](https://wccftech.com/adaptive-frame-generation-is-lossless-scalings-latest-feature/); [Techenclave](https://techenclave.com/t/lossless-scaling-3-1-adds-adaptive-frame-generation/273906)
- Adaptive FG has very slightly more latency than fixed-multiplier mode (press report; users disagree anecdotally) — [Wccftech](https://wccftech.com/adaptive-frame-generation-is-lossless-scalings-latest-feature/)
- LS 3.1 removed GDI capture; WGC is only offered on Windows 11 24H2+, otherwise it falls back to DXGI Desktop Duplication — [Techenclave](https://techenclave.com/t/lossless-scaling-3-1-adds-adaptive-frame-generation/273906)
- Community docs: WGC has "slightly more overhead than DXGI (usually negligible)"; DXGI has "minimal latency"; WGC recomposes MPO layers correctly while DXGI "can cause issues in some cases"; WGC only works correctly on Windows 11 24H2 because of a bug where it fails to capture at the target's framerate on older versions — [LS community docs: DXGI vs WGC](https://sageinfinity.github.io/docs/FAQ/dxgiwgc)
- Community dual-GPU benchmark protocol uses LSFG 3.1, Queue Target 2, Max Frame Latency 10, Sync Mode Off, and records GPU wattage per setting (the spreadsheet itself was not retrieved) — [Steam: Dual GPU Max Capability Spreadsheet](https://steamcommunity.com/app/993090/discussions/0/598533649122632089/)
- Other community guides instead recommend Queue Target 0, Sync Mode Off, Max Frame Latency 3 for daily use (sources disagree; behavior changed across versions) — [Steam guide](https://steamcommunity.com/sharedfiles/filedetails/?id=3622439320); [tech-insider 2026 guide](https://tech-insider.org/lossless-scaling-setup-2026/)
- Power anecdote (Steam user, RTX 3080 Ti, 1440p, RDR2): uncapped 107 fps at 100% GPU and ~310 W; with base capped (~53 fps) plus LSFG 3x, 159 fps at ~75% GPU and ~260 W. I.e. capping base fps + FG used less power than native uncapped — [Steam discussion](https://steamcommunity.com/app/993090/discussions/0/604147932849006401/) (via search summary; single anecdote)
- Overhead anecdote (GTX 1050 Ti, 1080p, Gurumin): GPU usage rose from 14% to 36% with LS frame gen — [Steam discussions](https://steamcommunity.com/app/993090/discussions/0/598515617325152607) (anecdotal)
- Community power tip: cap the base frame rate so GPU usage stays around 85%; improves pacing and saves power vs. uncapped — same Steam discussion set (anecdotal)
- Dual GPU reported gain: ~54 fps single card vs ~70 fps dual (community guide); one user moving the display to an RTX 4080 Super with an Arc B580 generating reported 80+ to 144 fps at 4K "with no noticeable input lag" — [Hone](https://hone.gg/blog/lossless-scaling-the-future-of-performance/); [Steam spreadsheet thread comments](https://steamcommunity.com/app/993090/discussions/0/598533649122632089/)
- Community docs: Intel and AMD GPUs outperform comparable NVIDIA GPUs at LSFG "largely due to stronger FP16 compute and more suitable architectures" — [LS Dual GPU Guide](https://sageinfinity.github.io/docs/Guides/DualGPUGuide)

### Inferences
- LSFG's published cost cuts are all "do less flow work": smaller network (LSFG 3), a lighter mode, and lower flow sampling density. Our app is already at 1/4-res flow; the equivalent next lever is a smaller/cheaper flow net (the queued small-model training), or an adaptive flow scale that drops further only at high base fps or high GPU temperature.
- The 3080 Ti anecdote suggests the biggest power/heat win is not in the FG kernel but in capping the game's base fps below its uncapped rate. For our 60 fps-cap case the generation cost (2.9 ms per real frame, ~17% of a 16.7 ms frame) is the marginal cost; LS users trade this by lowering the cap (e.g. 48-55 base with 2.6-3x).
- A "disable below N fps" floor (LSFG uses 10 fps) is a cheap safeguard for menus/loading screens; our standby mode already covers the high-fps end.
- Queue Target 0 vs 1 is directly analogous to our design (we use the newest frame). LS's default is 1, which suggests that a one-frame capture buffer was needed for stability under high GPU load; worth A/B testing if we see capture hitches.

### Gaps
- No primary-source description of LSFG internals (it is closed source; it is commonly described as DirectX compute shaders, but I found no developer statement of the API/precision in this pass).
- No controlled power/temperature benchmark of LSFG (wall or board power, with/without, same cap). Only anecdotes.
- The community "Secondary GPU Max LSFG Capability" spreadsheet numbers (including iGPUs) were not retrievable as text.

## 2. AMD AFMF 1/2, FSR 3/3.1 FG, NVIDIA Smooth Motion, DLSS 4 FG: cost-cutting design choices and overhead numbers

### Takeaway
Vendors cut cost by (a) running optical flow + generation on an async compute queue so it overlaps the game's graphics
work, (b) using a cheaper flow estimator (DLSS 4 swapped hardware OFA for an AI flow net: 40% faster, 30% less VRAM, one run
per rendered frame), (c) a "performance" quality tier for weak GPUs/iGPUs (AFMF 2), (d) skipping/falling back on fast motion
(AFMF 1, tuned in AFMF 2), and (e) dedicated pacing hardware/threads (Blackwell flip metering, FSR 3 pacing thread).
Driver-level FG (Smooth Motion, AFMF) still costs base fps, roughly 10-15% per anecdotal reports.

### Cited Findings
- FSR 3 FG is two workloads (Optical Flow then Frame Generation); they "can run in asynchronous compute to reduce the impact on the game render pipeline"; on DX12 a replacement swapchain dispatches the async work, paces frames and hands images to the OS. The UE5 RHI backend does not run them async, so they are serialized "with an associated performance cost" — [GPUOpen: FSR 3 technical details](https://gpuopen.com/fsr3-in-games-technical-details/)
- GPUOpen integration advice: get the Present Queue integration working first, then move to async compute mode via context creation flags; the FSR 3 swapchain creates 2 extra CPU threads; pacing knobs include `safetyMarginInMs` and `allowHybridSpin` (present thread busy-spins or hybrid-spins until its target time) — [GPUOpen FSR FG swapchain docs](https://gpuopen.com/manuals/fsr_sdk/techniques/frame-interpolation-swap-chain/); [FSR sample](https://gpuopen.com/manuals/fsr_sdk/samples/super-resolution/)
- FSR 3 optical flow is derived from AFMF with changes for game input; AMD recommends FG only when the pre-interpolation (post-upscale) frame rate is at least 60 fps; with VSync on, pair with a game-side cap at half refresh; with VSync off it inserts wait events to keep present-to-present timing even — [GPUOpen: FSR 3 technical details](https://gpuopen.com/fsr3-in-games-technical-details/)
- AMD latency measurements (motion-to-photon): Forspoken RX 7900 XTX 4K: FSR3 Perf + FG 55 ms (164 fps) vs FSR3 Perf 48 ms (90 fps) vs native 81 ms (55 fps); Immortals of Aveum 7900 XTX 4K: 40 ms (167 fps) vs 37 ms (107 fps) vs 72 ms (57 fps). FG adds ~3-7 ms over upscaling-only in these tests — [GPUOpen: FSR 3 technical details](https://gpuopen.com/fsr3-in-games-technical-details/)
- FSR 3 renders UI on a "HUD-less" path (FG gets the scene before UI) in DX12 native, so UI is not warped — [GPUOpen](https://gpuopen.com/fsr3-in-games-technical-details/)
- AFMF 1 disabled frame generation during fast movements ("a major drawback"); AFMF 2 adds "Search Mode" (Auto/Standard/High) that reduces fallback at 1440p and above, and "Performance Mode" (Auto/Quality/Performance): Quality = AFMF 1 overhead, default on discrete GPUs; Performance = lighter, default on integrated graphics — [DSOGaming](https://www.dsogaming.com/news/amd-has-released-afmf2-beta-with-lower-latency-higher-performance-fast-motion-optimizations/); [HWCooling](https://hwcooling.net/en/afmf-2-universal-frame-generation-has-better-quality-performance); [AMD AFMF 2 release notes](https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-WIN-AFMF2-TECH-Preview.html) (AMD page timed out on fetch; details via press)
- A "~10% overhead" figure for AFMF 2 is from a TechPowerUp forum post, not AMD — [TechPowerUp forum](https://www.techpowerup.com/forums/posts/5299554) (anecdotal)
- NVIDIA Smooth Motion: driver-based AI model that infers one frame between two rendered frames, for games without DLSS FG. On Linux it is an implicit Vulkan layer (`VK_LAYER_NV_present`) and by default presents from an **asynchronous compute queue**; `NVPRESENT_QUEUE_FAMILY=1` switches to the graphics queue "at some performance cost" — [NVIDIA Linux driver README, ch. 39](https://download.nvidia.com/XFree86/Linux-x86_64/580.126.18/README/nvpresent.html)
- Smooth Motion came to RTX 40 via preview driver 590.26, then Game Ready 581.08 — [Guru3D](https://www.guru3d.com/story/enable-smooth-motion-on-rtx-40-series-gpus-with-geforce-59026-preview-driver/); [Tom's Hardware](https://www.tomshardware.com/pc-components/gpu-drivers/nvidias-new-driver-update-finally-brings-smooth-motion-to-rtx-40-series-gpus-works-like-amds-fluid-motion-frames-and-claims-to-double-your-fps-with-a-single-click-in-any-game)
- Smooth Motion gains: PC Gamer measured +33.3% (Sons of the Forest) and +44% (Peak) on RTX 40, i.e. not a full 2x (base fps drops), with slightly more stutter in one game; PCGH measured +62% / +42% on an RTX 5080 in KCD 2; Tom's reports a WoW case 82 -> 164 fps — [PC Gamer](https://www.pcgamer.com/hardware/graphics-cards/rtx-40-series-graphics-cards-can-now-enable-frame-generation-in-unsupported-games-via-the-drivers-up-to-a-44-percent-fps-improvement-in-my-initial-tests/); [PCGH](https://www.pcgameshardware.de/Deep-Learning-Super-Sampling-Software-277618/Specials/Nvidia-Smooth-Motion-Frame-Generation-Test-1464936/); [Tom's Hardware](https://www.tomshardware.com/pc-components/gpu-drivers/nvidias-new-driver-update-finally-brings-smooth-motion-to-rtx-40-series-gpus-works-like-amds-fluid-motion-frames-and-claims-to-double-your-fps-with-a-single-click-in-any-game)
- Forum claim that Smooth Motion has a ~13% performance hit, more than AFMF 2 (unverified) — via [NVIDIA dev forum 580 thread](https://forums.developer.nvidia.com/t/580-release-feedback-discussion/341205?page=16) / search summary (anecdotal)
- DLSS 4 FG replaced the hardware Optical Flow Accelerator pass with an AI optical-flow model; NVIDIA claims 40% faster, 30% less VRAM, and one flow run per rendered frame even when generating multiple frames. Catanzaro: hardware OF failures "couldn't be undone with a smarter neural network" — [TechSpot](https://www.techspot.com/article/2945-nvidia-dlss-4/); [Digital Trends](https://digitaltrends.com/computing/nvidia-dlss-4-announcement) (NVIDIA claims, no independent verification found)
- Blackwell adds hardware flip metering in the display engine, reducing frame display variability 5-10x (NVIDIA claim); this is why Multi Frame Gen is RTX 50 only — [TechPowerUp RTX 50 deep dive](https://techpowerup.com/review/nvidia-geforce-rtx-50-technical-deep-dive/4.html); [Digital Trends](https://digitaltrends.com/computing/nvidia-dlss-4-announcement)

### Inferences
- Both AMD (FSR 3 async mode) and NVIDIA (Smooth Motion default on async compute queue) put generation on a **compute queue**, separate from the game's graphics queue. In our app, CUDA/TensorRT work already runs on the GPU's compute engine; the analogous step is a CUDA stream created with the highest stream priority (`cudaStreamCreateWithPriority`), combined with the process-level D3DKMT priority we already use. A compute queue can fill gaps in the game's graphics work rather than queue behind it.
- "One flow run per rendered frame" (DLSS 4) matches our design; never recompute flow for the same pair (e.g. when re-presenting).
- AFMF 1's fast-motion disable is both a quality and a cost lever: skip generation when flow magnitude is huge (like our scene-cut rule) and simply repeat/present the real frame. AFMF 2 moved toward fewer fallbacks, so the trend is quality-driven, but a "skip when motion > threshold" rule saves GPU time on exactly the frames where interpolation looks worst.
- AMD's own numbers show FG adds ~3-7 ms over the non-FG equivalent when the base is ~90-110 fps; our ~13.9 ms at 60 fps base is in the expected range for 1 frame of hold at 60 fps (16.7 ms / 2 pacing offset + generation), not an outlier.
- An AFMF-2-style tiered "performance mode" (cheaper net or lower flow scale) on low-power hardware is the vendor-blessed way to trade quality for power.

### Gaps
- No official ms cost of AFMF, Smooth Motion or FSR 3 FG on a given GPU found; GDC 2024 Snowdrop FSR 3 slides likely have numbers but were not fetched.
- No primary source on when Smooth Motion disables itself (scene cuts, fast motion, low fps) or on its flow resolution.
- No Digital Foundry or Hardware Unboxed latency capture for Smooth Motion was found in this pass.

## 3. Running parts of the pipeline on the Intel iGPU (Optimus laptops)

### Takeaway
Lossless Scaling officially supports generating on a second GPU, including an iGPU, and the key rule is that **the
display must be connected to the generating GPU** so generated frames are not copied back over PCIe. On an Optimus laptop
the iGPU already owns the internal panel, so the rule naturally favors iGPU generation. But community reports say Intel UHD
cannot do LSFG frame gen, Iris Xe is marginal (light games, 720p-900p), and Radeon 680M/780M-class is the practical floor.

### Cited Findings
- LS dual GPU data flow: render GPU produces frames -> copied over PCIe to the secondary GPU (~3-5 ms added latency) -> LS generates on the secondary -> secondary outputs to the display. If the display is on the render GPU, "the full output, including generated frames, must copy back over PCIe", heavily loading PCIe and memory controllers — [LS Dual GPU Guide](https://sageinfinity.github.io/docs/Guides/DualGPUGuide)
- PCIe bandwidth guide (incl. HDR and headroom): PCIe 3.0 x4 supports ~360 fps at 1080p, 230 at 1440p, 60 at 4K; 4.0 x4: 540 / 320 / 165 — [LS Dual GPU Guide](https://sageinfinity.github.io/docs/Guides/DualGPUGuide)
- Cross-GPU copy costs CPU too: ~5-15% in all-core CPU-bound scenarios and 1-3% in partial-core scenarios (one tester, Ryzen 9 3900X + Arc B570; "not tested extensively") — [LS Dual GPU Guide](https://sageinfinity.github.io/docs/Guides/DualGPUGuide)
- iGPU performance varies widely by laptop TDP and RAM config; Radeon 780M-class recommended above 1080p at high refresh — [LS Dual GPU Guide](https://sageinfinity.github.io/docs/Guides/DualGPUGuide)
- Community: "Intel UHD graphics can be used for basic upscaling, but will not support frame generation"; Iris Xe works best with lighter games at 720p-900p; usable iGPU roughly Iris Xe / 680M class; an Intel-iGPU user said it "rarely helps" — [egpu.io thread](https://egpu.io/forums/pro-applications/lossless-scaling-app/); [Steam spreadsheet thread](https://steamcommunity.com/app/993090/discussions/0/598533649122632089/); [thetoolstrunk](https://thetoolstrunk.com/does-lossless-scaling-work-on-integrated-graphics/) (community, 2024-2025)
- A Steam post notes that scaling on a dGPU while driving a built-in display requires copying frames back from the iGPU, so iGPU-side scaling is often preferred in that case; an eGPU user found dGPU-render + LS-on-iGPU with the internal panel reduced Thunderbolt traffic — via search summary of [Steam LS discussions](https://steamcommunity.com/app/993090/discussions/0/594016978256007124/?l=english&ctp=2) and [egpu.io](https://egpu.io/forums/pro-applications/lossless-scaling-app/)
- A 2024 thread reported wrong base-fps readings (e.g. 60/20) on Optimus laptops because the iGPU drives the screen; workarounds: external monitor on the dGPU, disabling the iGPU, or setting the preferred GPU in LS — [Steam LS discussions](https://steamcommunity.com/app/993090/discussions/0/4355625227127413338) (via search summary)
- A Radeon 680M user generating on the iGPU that drives the built-in display hit power throttling and driver crashes, with fluctuating iGPU performance — via search summary of Steam LS discussions (anecdotal)
- Setup pattern (desktop): set game to "High performance" GPU and LS to "Power saving" in Windows Graphics settings, and choose the Preferred GPU in LS — [How-To Geek](https://www.howtogeek.com/your-igpu-can-handle-frame-generation/)
- AMD defaults AFMF 2 to its lighter "Performance" mode on integrated graphics — [HWCooling](https://hwcooling.net/en/afmf-2-universal-frame-generation-has-better-quality-performance)
- Microsoft: on multi-GPU laptops content may have to migrate between GPUs as part of present/composition, and the cost rises with resolution; consider lower-resolution swapchains when possible to cut cross-GPU bandwidth — [Microsoft Learn: use DXGI flip model](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/for-best-performance--use-dxgi-flip-model)

### Inferences
- On our Optimus laptop, every overlay frame we present from the dGPU (real + generated, 2x the game rate) is copied dGPU -> iGPU for scan-out. Doing the final warp/blend and present on the iGPU would remove the doubled cross-adapter traffic: only the real frames (already copied once for DWM composition of the game window) plus a tiny 1/4-res flow field (e.g. 480x270x2 fp16 ≈ 0.5 MB at 1080p) would cross. This is the closest analog to LS's "display on the generating GPU" rule.
- A split design is plausible: TensorRT flow on the dGPU (2.07 ms, needs tensor cores), fused warp/blend + present on the iGPU as a D3D11 compute shader. It would need a port of `fused_warp.cu` to HLSL (CUDA does not run on Intel), cross-adapter shared resources, and a check of which iGPU the LOQ has (many LOQ CPUs such as the i5-12450H have 48-EU UHD graphics, not Iris Xe; community reports say UHD is too weak for full LSFG, but a single warp+blend pass is much lighter than LSFG's whole pipeline). This is untested speculation; it must be measured (iGPU ms per 1080p warp, cross-adapter copy ms) before investing.
- Moving the whole pipeline to a UHD/Iris Xe iGPU is unlikely to be fast enough given community reports.
- A cheaper check first: measure how long the dGPU->iGPU present copy takes today (PresentMon / GPUView), since it is doubled by 2x generation.

### Gaps
- No project found that does the specific split "flow on dGPU, warp/present on iGPU".
- No measured numbers for Iris Xe / UHD LSFG capability; the community spreadsheet was not retrievable.
- No measured cost of the Optimus copy engine path per frame.

## 4. Capture and present overhead: WGC vs DXGI Duplication, independent flip / MPO, Optimus copy, MUX / Advanced Optimus

### Takeaway
No head-to-head public latency benchmark of WGC vs DXGI Desktop Duplication was found; community docs say WGC has slightly
more (usually negligible) overhead but better behavior with MPO and window capture, and LS now prefers WGC on Windows 11
24H2+. The most important present-side lever is getting the overlay swapchain into Independent Flip / MPO (DWM can sleep;
1 frame of latency with the waitable object). On Optimus there is a per-present cross-adapter copy; a MUX/dGPU-direct mode
removes it, but no measured latency numbers for that were found.

### Cited Findings
- Microsoft: flip-model swapchains give better performance and lower power than blt; with DirectFlip / Independent Flip the DWM "can go to sleep" and frames go to the screen "with the same efficiency as fullscreen exclusive"; MPO lets a sub-region window get a dedicated hardware scanout plane, and DWM can keep independent flip with other content on top via MPO or "reverse compose". PresentMon shows which mode is used — [Microsoft Learn: use DXGI flip model](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/for-best-performance--use-dxgi-flip-model)
- DirectFlip conditions: (1) buffers match screen size and window covers screen; (2) panel fitters: window covers screen and buffers within a hardware scaling factor (e.g. 0.25x-4x); (3) MPO: buffers within a scaling factor of the window size. Query support with `IDXGIOutput6::CheckHardwareCompositionSupport` — [Microsoft Learn](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/for-best-performance--use-dxgi-flip-model)
- With `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` in Independent Flip you can reach 1 frame of latency; `ALLOW_TEARING` can go lower "even in a window on systems with multi-plane overlay support"; FLIP_DISCARD enables reverse composition (less DWM work) — [Microsoft Learn](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/for-best-performance--use-dxgi-flip-model)
- Microsoft: the first GPU write to the back buffer stalls until the buffer is available; delay it as late in the frame as possible — [Microsoft Learn](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/for-best-performance--use-dxgi-flip-model)
- Microsoft: blt presents across hybrid GPUs got extra anti-tearing work in the April 2018 update that "may affect overall performance" at high fps / high res; switch to flip model on these systems — [Microsoft Learn](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/for-best-performance--use-dxgi-flip-model)
- LS community MPO page: MPO gives lower latency (direct scan-out) and better power efficiency (display engine composition); but MPO has known bugs on Windows 11 24H2, and overlays (Discord, Steam, Game Bar, RTSS), HDR, VRR, 144 Hz+ add risk; RTX HDR may auto-disable MPO — [LS community docs: MPO](https://sageinfinity.github.io/docs/FAQ/mpo)
- WGC vs DXGI: WGC "slightly more overhead than DXGI (usually negligible)", DXGI "minimal latency" but full-monitor only and needs adapter matching on multi-GPU; WGC leaves GPU abstraction to the OS — [LS community docs](https://sageinfinity.github.io/docs/FAQ/dxgiwgc)
- Magpie (open-source window scaler with the same capture-overlay architecture) recommends Graphics Capture "as it provides the best compatibility and smoothness"; no latency numbers — [Magpie wiki](https://github.com/Blinue/Magpie/wiki/Comparison-of-capture-methods)
- Optimus path: dGPU renders, the NVIDIA copy engine DMAs the finished frame from VRAM to system memory shared with the iGPU, which scans out; a MUX bypasses this. Claimed effect: 5-15% more FPS in GPU-bound titles and "slightly lower" input lag (enthusiast guide, not measured); another source says the direct connection affects framerate more than latency — [tier1settings](https://tier1settings.com/mux-switch-advanced-optimus-explained/); [LaptopMag](https://www.laptopmag.com/uk/features/should-you-get-a-mux-switch-enabled-gaming-laptop)
- Advanced Optimus switches display path without reboot; G-SYNC on the internal panel requires the dGPU-direct path — [tier1settings](https://tier1settings.com/mux-switch-advanced-optimus-explained/)
- OBS users report DXGI Desktop Duplication can hurt game performance (forum) — [OBS forum](https://obsproject.com/forum/threads/using-capture-method-dxgi-desktop-duplication-ruins-performance-on-games.154062)

### Inferences
- Our overlay is a full-screen-sized, topmost, click-through flip-discard window. Verify with PresentMon that it gets "Hardware: Independent Flip" or "Hardware Composed: Independent Flip" rather than "Composed: Flip". If composed, the DWM does an extra full-screen composition per present (and on Optimus, iGPU-side work), adding latency and power. Transparent/layered or click-through window styles can block independent flip; this needs testing.
- If the LOQ's BIOS has a dGPU-only (MUX) mode, using it removes the Optimus copy of both real and generated frames and lets the overlay present directly on the dGPU's display path. Must be measured (PresentMon latency, board power) since no published numbers exist.
- Presenting real + generated at 2x doubles the per-present Optimus copy cost; the iGPU-present idea in section 3 or a MUX mode addresses that.
- Keep WGC (our choice) — LS and Magpie both prefer it on Windows 11 24H2+.

### Gaps
- No public numeric WGC vs DXGI latency or GPU-cost benchmark.
- No measured Optimus vs MUX latency numbers (only qualitative claims).
- Whether a WS_EX_TRANSPARENT/layered topmost overlay can get MPO/independent flip is not documented in what I found.

## 5. Scheduling: GPU priority, async compute, avoiding waiting behind the game's frames

### Takeaway
Vendors avoid queuing behind the game by putting FG on a separate async compute queue (FSR 3 async mode; Smooth Motion
default), plus a dedicated pacing thread that spins to a target time (FSR 3). Windows HAGS moves scheduling to a GPU-side
processor but Windows still sets priority between contexts. I found no public documentation on D3DKMT realtime priority
for overlay apps; our own finding (REALTIME needed, HIGH useless) is not contradicted by anything found.

### Cited Findings
- FSR 3 runs OF + FG on async compute "to reduce the impact on the game render pipeline"; serialized execution (UE5 RHI path) has a performance cost — [GPUOpen](https://gpuopen.com/fsr3-in-games-technical-details/)
- Smooth Motion defaults to presenting from an async compute queue; forcing the graphics queue costs performance — [NVIDIA Linux README](https://download.nvidia.com/XFree86/Linux-x86_64/580.126.18/README/nvpresent.html)
- FSR 3 pacing: a present thread busy-spins or hybrid-spins until the target present time, with a configurable safety margin in ms — [FSR sample docs](https://gpuopen.com/manuals/fsr_sdk/samples/super-resolution/)
- HAGS: most GPU scheduling moves to a GPU-side scheduling processor; Windows keeps the prioritization role; Tom's testing found the effect "mostly much ado about nothing" — [Tom's Hardware](https://www.tomshardware.com/news/microsoft-explains-gpu-hardware-scheduling-aims-to-improve-input-lag)
- LS community docs suggest turning off HAGS as an MPO-flicker troubleshooting step (not a performance claim) — [LS community docs: MPO](https://sageinfinity.github.io/docs/FAQ/mpo)
- Blackwell moves frame pacing to display-engine hardware (flip metering), taking it off the CPU — [TechPowerUp](https://techpowerup.com/review/nvidia-geforce-rtx-50-technical-deep-dive/4.html)
- AMD recommends a game-side frame cap (half refresh with VSync) when using FG — [GPUOpen](https://gpuopen.com/fsr3-in-games-technical-details/)

### Inferences
- Copyable today: (1) high-priority CUDA stream for TensorRT + warp (stream priority affects block scheduling within our context, while D3DKMT REALTIME affects cross-process context switching); (2) an FSR-3-style present thread that waits (hybrid spin) to an exact target time for the real frame, so pacing does not depend on DWM wakeups; (3) advise or enforce a game fps cap (in-game, RTSS or NVIDIA control panel) a bit below what the GPU can sustain, because a GPU-bound game at 100% is what makes our work queue behind it and also what pushes the GPU to 87 C. The 3080 Ti anecdote (310 W -> 260 W with capped base + LSFG) supports this.
- The GPU-temperature problem is mostly a total-power problem: lowering the cap (e.g. 55 instead of 60 base) or the power limit, plus a cheaper flow net, will move temperature more than presentation tweaks.

### Gaps
- No public doc or benchmark on D3DKMTSetProcessSchedulingPriorityClass REALTIME for overlays, or on its effect on the game's frame times.
- No published data on how much async compute overlap a capture-based FG app actually gets on a GPU-bound Ampere laptop GPU.
