# Image-quality improvement outside the game: capture/post-process upscaling, sharpening and AA (as of Nov 2026)

Scope: what a capture + overlay app (like the user's Framegen: WGC capture -> TensorRT flow at 1/4 res -> CUDA warp -> topmost overlay, RTX 3050 6GB Laptop capped at 1400 MHz, 1080p144 panel) could add for image quality, and what other tools do. Research was done 2026-11-16. Several sources are older (2021-2025) and are labelled.

## 1. Lossless Scaling: scaling modes, quality vs DLSS/FSR 2+, cost, LS1 reviews

### Takeaway
Lossless Scaling ships a menu of single-frame (spatial) scalers: LS1 (its own small ML net), SGSR 1 (added in a Feb 2026 beta), FSR 1, NIS, Bicubic+CAS (BCAS), Integer, xBR and Anime4K. The community ranks them LS1 > SGSR/BCAS > FSR > NIS > xBR. All of them are clearly worse than in-game DLSS/FSR 2+/XeSS, which use motion vectors. Typical LS advice is a mild ~1.2x upscale at 1080p (900p internal), not 2x.

### Cited Findings
- Scaler list: LS1 (proprietary ML), AMD FSR, NVIDIA NIS, Integer/xBR, Anime4K, Bicubic+CAS. Modern 3D games -> LS1 or FSR; pixel art -> Integer/xBR; anime -> Anime4K. — [Corsair: Lossless Scaling, everything you need to know](https://www.corsair.com/explorer/gamer/gaming-pcs/lossless-scaling-everything-you-need-to-know/)
- A Feb 15 2026 VideoCardz headline reports that "Lossless Scaling beta now features 'Snapdragon Game Super Resolution 1' option". I saw only the headline, and only on a scraped mirror. Unverified. — [mirror of VideoCardz headline](https://face.meei.harvard.edu/guide-to-lossless-scaling/lossless-scaling-beta-now-features-andamp-quot-snapdragon-game-super-resolution-1andamp-quot-option-videocardz-com)
- The developer describes LS1 as a small, fast, general-purpose neural network optimised for 1x–2x scale factors. The developer claims performance and quality similar to FSR, and better in many cases. This is a developer claim; the original page returned 403 and was read via search summary. — [losslessscaling.com: Introducing LS1](https://losslessscaling.com/introducing-a-new-scaling-type-ls1/)
- Community FAQ (no dates given):
  - **Ranking:** LS1 > SGSR/BCAS > FSR > NIS > xBR, varying by game. The upscalers are "not anti-aliasing replacements": keep in-game AA on.
  - **Cost:** SGSR and Bicubic-CAS are generally the lightest. FSR 1.1 and LS1 "Performance" cost about the same, with LS1 slightly heavier. Non-performance LS1 is the heaviest. Anime4K's large models are "very computationally heavy".
  - **LS1:** sharpness 0–1 preferred; 2–4 causes haloing and dithering in motion.
  - **FSR:** can lose clarity in high-contrast areas and show "swirling" on alpha effects.
  - **NIS:** "generally not recommended" because aggressive sharpening causes ringing and haloing.
  - **BCAS:** can look soft in motion with particles and reflections.
  - **Anime4K:** meant for 1080p->4K anime; LS1 often looks similar or better at lower cost.
  - **Recommended factors:** about x1.20 at 1080p (900p internal), x1.33 at 1440p, x1.2–1.5 at 4K.
  - **Capture caveat:** scaling without frame generation can cause unstable capture or dropped frames with WGC/DXGI.
  — [Lossless Scaling community FAQ: scalers](https://sageinfinity.github.io/docs/FAQ/scalers)
- Reviewer (secondary summary of a GamersNexus video; outlet attribution unconfirmed): LS1 is spatial-only, with no engine motion data. It gives "a mild clarity boost in some cases" but often oversharpens or adds little, and does not come close to native 4K. — [Recapio summary of GN video](https://recapio.com/digest/the-7-performance-boost-lossless-scaling-lossless-frame-generation-image-quality-by-gamers-nexus)
- Community comparisons (2022–2025):
  - LS1 and FSR 1 are "pretty comparable" at 1080p, with LS1 slightly ahead.
  - FSR exaggerates sharpening artifacts less; LS1 keeps fine detail better.
  - NIS is "way too oversharpened".
  — [Steam discussion](https://steamcommunity.com/app/993090/discussions/0/4520010433855633121); [r/OptimizedGaming 2022 (mirror)](https://lr.eu.psf.lt/r/OptimizedGaming/comments/xkg6yh/ai_spatial_upscaling_any_game_lossless_scaling)
- If a game has DLSS/FSR 2+/XeSS built in, those achieve "far better quality than spatial upscaling" (Reddit guide). Corsair agrees that native DLSS offers better quality and lower latency. — [r/OptimizedGaming upscaling resource, Mar 2025 (mirror)](https://reddit.birdcat.cafe/r/OptimizedGaming/comments/1jjl1t0/ultimate_lossless_scaling_upscaling_resource); [Corsair](https://www.corsair.com/explorer/gamer/gaming-pcs/lossless-scaling-everything-you-need-to-know/)
- On Linux/SteamOS, LS's upscaling option is not exposed; only frame generation runs. — [tech-insider 2026 (secondary)](https://tech-insider.org/lossless-scaling-setup-2026)
- Recent LS releases focused on frame generation, not scaling:
  - Lossless Scaling 3: up to 20x frame generation mode, Jan 2025. — [Notebookcheck](https://www.notebookcheck.net/Lossless-Scaling-3-launches-with-up-to-20x-frame-generation-mode.945883.0.html)
  - LSFG 3.1, June 2025: performance mode with up to 2x lower GPU load. — [Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/new-lossless-scaling-update-can-reduce-gpu-load-by-2x-version-3-1-could-be-the-most-potent-fsr-dlss-alternative-yet)
  - "Universal Frame Generation 2.0" (date not given in result). — [Wccftech](https://wccftech.com/lossless-scaling-universal-frame-generation-2-0-out-now-improves-efficiency-noticeably-reduces-artifacts/)

### Inferences
- LS's own users recommend only ~1.2x upscales at 1080p. That shows how little a spatial scaler can reconstruct: it trades about 30% of pixel shading (900p vs 1080p) for a modest softness penalty. It does not make a low-res game look high-res.
- For the user's games, which often already use in-game upscaling, the in-game temporal upscaler (DLSS/FSR 2+) should be preferred over any capture-side upscaler. Capture-side scaling only makes sense for games with no temporal upscaler, or as light sharpening on top.

### Gaps
- No official LS millisecond costs per scaler were found, and no LS 2026 changelog for scalers (only the SGSR beta headline).
- No Digital Foundry or Hardware Unboxed measured comparison of LS1 vs FSR1/DLSS was found.
- The LS1 network architecture is not published.

## 2. Magpie (open source): effects, cost, quality, code to learn from

### Takeaway
Magpie (GPLv3, Windows 10 1903+/11, D3D11 FL11) is the best open reference for what the user's app would do. It captures a window via Graphics Capture and similar methods and runs HLSL effect chains: FSR EASU/RCAS, NIS, CAS, SGSR, LCAS, Anime4K, FSRCNNX, NNEDI3, RAVU, CuNNy2, Lanczos, Jinc, SMAA, FXAA, deband and more. v0.13.0 (Oct 2026) is the latest stable. Its ML effects gained an FP16 path in v0.12.0, and an experimental ONNX/TensorRT build exists.

### Cited Findings
- Magpie is GPLv3 and requires Windows 10 v1903+ or 11 and DirectX feature level 11. Its README highlights Anime4K, FSR and CRT shaders. — [Magpie GitHub](https://github.com/Blinue/Magpie)
- Built-in effects (official wiki):
  - **Upscalers:** FSR_EASU, NIS (port, upscale only), SGSR (Snapdragon GSR v1 port), LCAS ("lightweight 3D scaling"), CAS_Scaling, Lanczos/Jinc with anti-ringing, Bicubic (lite variant for weak GPUs), FSRCNNX/FSRCNNX_LineArt, NNEDI3, RAVU, ACNet, Anime4K (including **Anime4K_3D_Upscale_US and 3D_AA_Upscale_US**, described for 3D game images), CuNNy2, k7_modernAnime, Ani4Kv2_ArtCNN, MMPX, xBRZ.
  - **Sharpeners:** CAS, FSR_RCAS, NVSharpen, LumaSharpen, AdaptiveSharpen, FineSharp.
  - **AA:** FXAA Medium/High/Ultra and SMAA Low–Ultra.
  - **Other:** Deband and ImageAdjustment.
  - The wiki gives no ms costs.
  — [Magpie wiki: Built-in effects](https://github.com/Blinue/Magpie/wiki/Built-in%20effects)
- Releases:
  - v0.13.0 (17 Oct 2026): adds SGSR, k7_modernAnime_FHD_x2 and Ani4Kv2_ArtCNN; removes the deprecated CuNNy family; optimises several effects.
  - v0.12.0 (10 Aug): windowed-mode scaling, FP16 support ("large speedups for most ML effects"), CuNNy2, NIS updated to 1.0.3, and a "minimum FPS setting to keep GPU clocks stable".
  - An experimental "onnx-preview2" build adds ONNX model support with ONNX Runtime + TensorRT.
  - v0.11.2 fixed low frame rates with Graphics Capture on Win11 24H2.
  — [Magpie releases](https://github.com/Blinue/Magpie/releases)

### Inferences
- Magpie's HLSL sources for FSR_EASU, RCAS, CAS, NIS, SGSR and SMAA are ready-made, readable references. All of them are D3D11 compute/pixel shaders that could run on the overlay's D3D11 device after the CUDA warp, with no CUDA needed. That keeps the "no CUDA in .cpp" rule trivially satisfied.
- Magpie's GPLv3 licence matters if code is copied. The upstream AMD (MIT), NVIDIA NIS (MIT) and Snapdragon GSR (BSD-3) sources are the cleaner originals to port.
- The "minimum FPS to keep GPU clocks stable" option mirrors the user's own clock and pacing concerns on a laptop.
- Its "3D" Anime4K variants and LCAS are the only ML/spatial effects Magpie markets for 3D games. The anime-oriented CNNs (CuNNy, ACNet, ArtCNN) are tuned for line art and tend to look plasticky on photoreal 3D content. This is a general observation, not measured here.

### Gaps
- No per-effect ms benchmarks for Magpie were found, and none on an RTX 3050.
- Release years on the GitHub page are implied (latest = Oct 2026), not printed.

## 3. Spatial upscalers/sharpeners: FSR 1 (EASU+RCAS), CAS, NIS, Snapdragon GSR: costs and quality

### Takeaway
All four are single-pass or two-pass full-screen shaders costing a few tenths of a ms at 1080p on mainstream GPUs. Estimated cost on the user's capped 3050 laptop is about 0.3–0.6 ms (inference). All are open source: MIT for FSR/CAS/NIS, BSD-3 for SGSR. All expect an already anti-aliased, tone-mapped, display-referred image, which is exactly what a captured frame is, except that the HUD is baked in. None can add detail the frame doesn't contain; they reconstruct edges and sharpen.

### Cited Findings
- **FSR 1** = EASU (edge-adaptive spatial upsampling) + RCAS (robust contrast-adaptive sharpening). It uses only the current frame. It takes "the current anti-aliased frame" and should be integrated after tone mapping. Licence: MIT. — [AMD GPUOpen FSR 1](https://gpuopen.com/fidelityfx-superresolution/)
- **FSR 1 cost** (AMD upper bounds, all quality modes):

  | Target | Mainstream (RX 5700 XT / RTX 2060 Super) | Performance (RX 6700 XT / RTX 3060 Ti) | Enthusiast (6800 XT / 3080) |
  |---|---|---|---|
  | 1440p | ≤0.50 ms | ≤0.30 ms | ≤0.20 ms |
  | 4K | ≤1.0 ms | ≤0.60 ms | ≤0.40 ms |

  No 1080p row is given. — [AMD GPUOpen FSR 1](https://gpuopen.com/fidelityfx-superresolution/)
- **CAS** "generally costs a few tenths of a millisecond", the typical cost of a full-screen pass, and is designed to be folded into other passes. — [AMD GPUOpen CAS (via search snippet)](https://gpuopen.com/?p=61862)
- Older reviews (2019) of CAS: Radeon Image Sharpening (CAS-based) cost "a mere 1 to 2 percent" in Metro. — [TechSpot RIS vs DLSS](https://www.techspot.com/article/1873-radeon-image-sharpening-vs-nvidia-dlss/)
- **NIS** (NVIDIA Image Scaling SDK v1.0.3, MIT):
  - NVScaler is "a 6-tap scaling filter combined with 4 directional scaling and adaptive sharpening filters". NVSharpen is sharpening only.
  - It must run "during the post-processing phase after tone-mapping". Film grain goes after it; bloom and motion blur before it.
  - It has an fp16 path and per-architecture block-size tuning.
  - No ms figures are published.
  — [NVIDIA NIS GitHub](https://github.com/NVIDIAGameWorks/NVIDIAImageScaling)
- NIS in the driver doesn't use tensor cores and runs on GTX 745 and up. One DOTA 2 test went from 150 to 138 fps at 1080p with NIS on. That is about 0.6 ms per frame (my arithmetic: 6.67 vs 7.25 ms), but the test conditions are unclear. Sharpening level did not change performance. — [gamingpcbuilder NIS test](https://www.gamingpcbuilder.com/nvidia-image-scaling-tested/)
- **Snapdragon GSR 1:**
  - "Single GPU shader pass" with a "12-tap Lanczos-like scaling filter and adaptive sharpening filter". Licence: BSD-3.
  - SGSR 2 is a temporal variant that needs engine inputs.
  - A mirror reports about 0.30 ms (8 Gen 2), 0.36 ms (8 Gen 1) and 0.48 ms (SD888) for a 1240x576 input. These numbers are unverified.
  — [Snapdragon GSR GitHub](https://github.com/quic/snapdragon-gsr)
- Quality ranking among these (community, LS context): SGSR ≈ BCAS > FSR > NIS. NIS is criticised for ringing and haloing; FSR for swirling on alpha effects. — [LS community FAQ](https://sageinfinity.github.io/docs/FAQ/scalers)
- Igor's Lab did a detailed 2021 quality check of driver NIS vs AMD RSR (FSR 1 in the driver). — [Igor's Lab](https://igorslab.de/en/amd-radeon-super-resolution-vs-nvidia-image-scaling-driver-based-upscaling-in-practice-test/9)

### Inferences
- **Cost estimate for the user's GPU.** 1080p is about 56% of the pixels of 1440p. A rough guess puts the capped 3050 Laptop (2048 CUDA cores at 1.4 GHz, about 5.7 FP32 TFLOPS) at roughly half the throughput of an RTX 2060 Super. That gives FSR 1 or NIS at 1080p output somewhere around 0.3–0.6 ms, and CAS-only around 0.2–0.3 ms. These must be measured: the per-frame budget is about 8.3 ms at 120 Hz with generation already taking 2.5–3.5 ms per real frame.
- **Cheapest quality win with no upscaling: CAS or RCAS sharpening.** Apply it once per presented frame at 1080p, or better, once per *real* frame before warping, so generated frames inherit it at no extra cost.
  - This partly counteracts the softness that TAA and in-game upscalers leave.
  - It will also sharpen warp artifacts if applied after generation.
  - The HUD will get sharpened too. Usually fine, but text can ring with NIS-style sharpening.
- **Which upscaler to port first.** SGSR 1 (one pass, 12 taps, BSD-3) or FSR 1 EASU+RCAS (MIT, well documented) are the best candidates. NIS is likely worse on game content per community feedback, though its scaler at low sharpness is reported as decent.

### Gaps
- No measured ms numbers at 1080p for FSR1/NIS/CAS/SGSR on an RTX 3050 or 3050 Laptop; this needs a local benchmark.
- No rigorous (PSNR/LPIPS) comparison of FSR1 vs NIS vs SGSR on game frames was found.

## 4. ML single-image (and light video) super-resolution in real time at 1080p on ~RTX 3050

### Takeaway
Real-time ML SR to 1080p is feasible but not cheap.
- **GameSR (IEEE Trans. on Games, 2026):** the best-documented game-specific example. 138K parameters, a ConvLSTM for temporal context, Torch-TensorRT mixed precision. It takes 4.1 ms for 540p->1080p on an RTX A4000, and beats generic SR models by 2.5–5 dB PSNR over bicubic on CS2. But it is trained **per game**.
- **Generic efficient SR nets:** RT4KSR takes about 15 ms; IMDN/EDSR take over 120 ms on the same GPU.
- **On the user's GPU:** scaled to a capped 3050 Laptop, even GameSR-class models would likely cost about 10–15 ms (inference), which blows the frame-gen budget.
- **Cheapest ML option:** an ESPCN/FSRCNN-sized net (tens of K params), or LS1-style "small fast" nets, around 1–3 ms (unmeasured).

### Cited Findings
- **GameSR**, "Real-Time Super-Resolution for Interactive Gaming" (Rehman, Shirmohammadi, Amer, Hefeeda; IEEE Transactions on Games, DOI 10.1109/TG.2026.3710843):
  - **Architecture and inputs:** works "entirely without motion vectors, depth buffers, or any engine-level data" on (compressed) rendered frames. PixelUnshuffle -> reparameterised feature-extraction blocks -> lightweight ConvLSTM for temporal info -> upsample. 138K parameters.
  - **Speed:** 2x to 1080p reaches about 240 fps, which is **4.12 ms/frame on an RTX A4000** via Torch-TensorRT (kernel fusion, mixed precision). 1080p->4K takes 14.3 ms; 720p->2K takes 7 ms.
  - **Baselines on the same GPU:** RT4KSR about 15 ms; IMDN 121 ms; EDSR 160 ms; LatticeNet 154 ms; SwinIR 1972 ms.
  - **PSNR, 2x on CS2:**

    | Model | PSNR (dB) |
    |---|---|
    | Bicubic | 32.50 |
    | RT4KSR | 33.74 |
    | IMDN | 35.38 |
    | SwinIR | 35.92 |
    | GameSR | 37.99 |

    On Overwatch 2: bicubic 35.22 vs GameSR 40.36.
  - **Temporal ablation:** removing the ConvLSTM drops PSNR by 5 dB on CS2. The authors say implicit temporal modelling "recovers a substantial portion" of what motion vectors give, but "the remaining gap likely requires access to accurate motion vectors and depth".
  - **No-reference perceptual scores** (NDNetGaming/VSFA): GameSR 4.9/0.83 vs FSR 1.0 at 5.0/0.89 on CS2, so slightly *behind* FSR 1 there. On OW2: GameSR 4.76/0.81 vs FSR 2.2 at 4.81/0.81 and DLSS 3.5 at 4.93/0.88.
  - **Training:** data-centric and per-title; it exploits each game's "recurring textures, HUD elements, and structured motion patterns".
  — [GameSR paper PDF (SFU)](https://www.cs.sfu.ca/~mhefeeda/Papers/tg26_GameSR.pdf)
- The NTIRE 2025 Efficient SR challenge (x4, 244 entrants, 43 valid teams) optimises runtime, params and FLOPs at about 26.9 dB DIV2K_LSDIR. Some entries report latency on an A100, not consumer or laptop GPUs. — [NTIRE 2025 ESR report, arXiv 2504.10686](https://arxiv.org/html/2504.10686v1)
- **NVIDIA RTX Video Super Resolution (2023+):**
  - Runs on tensor cores; Ampere and later because the network uses sparsity.
  - On an RTX 3050 it drew about 3 W extra, and "Tensor cores aren't even close to maxed out".
  - Laptops must be on mains power.
  - Quality levels 1–4; reports say higher levels need RTX 3070 or 4070 Ti and up (sources differ).
  - It is exposed for video (browsers, RTX Video SDK), not as a game-capture filter.
  — [Tom's Hardware VSR test](https://www.tomshardware.com/news/nvidia-vsr-video-upscaling-tested); [Digital Trends](https://digitaltrends.com/computing/nvidia-rtx-video-super-resolution-vsr-how-to-use); [NVIDIA RTX Video SDK](https://developer.nvidia.com/rtx-video-sdk/getting-started)
- Magpie v0.12.0 notes "large speedups" for its ML effects (FSRCNNX, CuNNy2, etc.) from FP16. The experimental ONNX build adds TensorRT. — [Magpie releases](https://github.com/Blinue/Magpie/releases)

### Inferences
- **Scaling GameSR to the user's GPU (rough).** An RTX A4000 has about 19 FP32 TFLOPS and 448 GB/s; a 3050 Laptop capped at 1400 MHz has about 5.7 TFLOPS and about 192 GB/s. That puts GameSR's 4.1 ms at roughly **10–15 ms** on the user's GPU, too slow next to 2.5–3.5 ms of generation within an 8.3 ms present interval (120 Hz) or a 33 ms real-frame interval.
- **What would fit.** The user's own flow net costs 2.07 ms at 1/4 res. A 2x SR net from 540p (about 4x the pixels of the flow net's input) would need to be very thin, ESPCN/FSRCNN-like with about 10–50K params, to fit 2–3 ms.
- **Train it on the user's own clips.** GameSR shows per-game or genre-specific training is what makes tiny nets beat bigger generic ones. The user already has `clips_games/` and a training box (idi), so a tiny SR net trained on their own game captures, with downscale->upscale pairs and PSNR against the real 1080p frame, is a natural experiment that fits their "measure on every frame of real clips" rule.
- **Training-data caveat.** Captured 1080p frames are themselves often TAA'd/upscaled. Training pairs made by downscaling them teach the net to reproduce that soft look, not true native detail.
- **HUD and text.** Generic GAN-style SR (Real-ESRGAN family) hallucinates texture and distorts text and HUD. PSNR-trained small CNNs are safer but give smaller perceptual gains. GameSR's slight *loss* to FSR 1 on CS2's no-reference metrics shows that ML SR is not automatically better than a good spatial filter.

### Gaps
- No published TensorRT fp16 ms numbers for Real-ESRGAN-compact/SRVGGNet, ESPCN or FSRCNN at 540p->1080p on an RTX 3050 were found. vs-mlrt benchmark tables exist for RTX 3090/4090 but the relevant rows weren't retrieved. — [vs-mlrt releases](https://github.com/AmusementClub/vs-mlrt/releases/)
- RTX VSR's architecture, cost in ms, and any way to apply it to a game-capture swapchain were not found.
- GameSR code and weights availability was not checked (the paper footnote links sample videos only).

## 5. Fundamental limit of spatial upscaling, and could a capture app do temporal accumulation with its own optical flow?

### Takeaway
Temporal upscalers (DLSS/FSR 2+/XeSS) get real extra detail because the engine **jitters the camera's sub-pixel sample positions every frame** and supplies exact motion vectors. Over several frames each output pixel then gets genuinely new samples. A capture app sees only final frames with no jitter, so a static scene gives it no new information at all. Moving scenes do provide natural sub-pixel shifts (like hand tremor in Google's burst SR), so flow-based multi-frame accumulation can recover some detail and stabilise shimmer. Existing evidence is mixed:
- GameSR's implicit temporal module adds 5 dB.
- ReShade's TFAA uses estimated optical flow for post-process temporal AA.

But the remaining gap "likely requires accurate motion vectors and depth".

### Cited Findings
- **FSR 2 needs jitter.** Pixels are sampled with a varying offset "so that gradually one sample in successive frames actually provides more detailed information than if its position was just static". AMD's SDK requires sub-pixel jitter in the projection matrix (`ffxFsr2GetJitterOffset`) and per-pixel motion vectors. It "is not possible to force the upscaling without game's cooperation like FSR 1.0 does". — [TechPowerUp FSR 2.0 review](https://techpowerup.com/review/amd-fidelity-fx-fsr-20); [hwcooling FSR 2.0 details](https://www.hwcooling.net/en/amd-reveals-details-of-fsr-2-0-its-temporal-dlss-2-0-competitor/); [AMD GDC 2023 Temporal Upscaling](https://gpuopen.com/gdc-presentations/2023/GDC-2023-Temporal-Upscaling.pdf)
- **Handheld Multi-Frame SR** (Wronski et al., Google, SIGGRAPH 2019): natural hand tremor gives offsets "sufficiently random in the subpixel domain" for multi-frame SR. It is robust to local motion and occlusion. It took about 100 ms per 12 MP frame on 2019 phones and shipped as Super-Res Zoom. This is the closest analogue to "jitter from natural motion". — [arXiv 1905.03277](https://arxiv.org/abs/1905.03277v2)
- **GameSR** shows implicit temporal modelling from RGB frames only (ConvLSTM, no flow) adds about 5 dB PSNR on CS2 vs the same net without it. The authors attribute the remaining gap to DLSS/FSR to the information gap (motion vectors, depth), not model size. — [GameSR PDF](https://www.cs.sfu.ca/~mhefeeda/Papers/tg26_GameSR.pdf)
- **ReShade TFAA** (JakobPCoder) is a post-process temporal filter that "adds to existing non-temporal anti-aliasing". It requires Marty McFly's iMMERSE LAUNCHPAD, which provides "motion vectors (through Optical Flow)" computed between consecutive frames. Licence CC BY-NC 4.0. Users report Launchpad optical flow "broken on newer ReShade" (Reddit, 2024) and mixed visible gains. — [ReshadeTFAA repo](https://uithub.com/JakobPCoder/ReshadeTFAA); [iMMERSE Launchpad guide](https://guides-martysmods-com.pages.dev/shaders/immerse/launchpad); [r/MotionClarity thread 2024 (mirror)](https://cal1.lr.ggtyler.dev/r/MotionClarity/comments/18ygbu7/reshade_aa_addon_release/kiurtwx/?context=3)
- **TDAA** (ReShade) is an image-only temporal shader that "relies entirely on image analysis rather than reprojection" because ReShade lacks motion vectors. — [reshade.me TDAA thread](https://reshade.me/forum/shader-presentation/10318-tdaa-temporal-detail-anti-aliasing)
- Video SR methods that use explicit flow (BasicVSR++, RLSP etc.) report "tens of milliseconds per frame". — [GameSR PDF, related work](https://www.cs.sfu.ca/~mhefeeda/Papers/tg26_GameSR.pdf)

### Inferences
- **The user's app already has most of a TAA-style accumulator.** It computes flow every real frame (1/4 res, 2.07 ms) and already has a warp kernel. A "flow-reprojected history + neighbourhood clamp + exponential blend" pass at output resolution is roughly one more fused CUDA kernel, maybe 0.3–0.8 ms at 1080p (estimate, unmeasured). Expected effects:
  - **Gain:** temporal stability (less shimmer on aliased edges and foliage) and some detail from natural sub-pixel motion while the camera moves.
  - **No gain** on static shots: without jitter the samples repeat.
  - **Risks:** ghosting and smearing where 1/4-res flow is wrong (thin geometry, particles, HUD), and extra blur if the game already runs TAA. Most modern games do, so accumulating on top of TAA mostly just adds more blur.
- **Where it pays off most.** Games with no or weak TAA (forward renderers like CS2, older titles), and as a "TAA for games without TAA" mode. For games already on DLSS/FSR 2+, gains are likely small.
- **Verification would need care.** The game's middle-frame trick doesn't apply here. Ground truth would need native-res captures of the same scene, or a synthetic downscale of real clips with known sub-pixel shifts. Per the user's rules, test on every frame of real clips.
- **Text and HUD.** A HUD mask or detection (static-pixel detection over many frames) would be needed to stop HUD ghosting. The scene-cut rule (`demo.py: is_cut()`) should reset history.

### Gaps
- No existing open project was found that does flow-based *temporal super-resolution* (not just AA) from captured game frames in real time on consumer GPUs. GameSR is closest, but it uses implicit ConvLSTM, not explicit flow, and is aimed at cloud-gaming clients.
- No quantitative evaluation of TFAA/Launchpad quality or cost was found.

## 6. ReShade (SMAA, CAS, LumaSharpen, etc.): anti-cheat risk and cost

### Takeaway
ReShade 6.8.0 (Aug 2, 2026) injects into the game's graphics API. That is the opposite of the user's no-injection design, and per-game anti-cheat risk is real. It is fine as a **user-side** option for single-player games. In multiplayer it automatically disables depth access. The "full add-on" build is unsigned and higher risk. The effects themselves are cheap (CAS/SMAA cost tenths of a ms) and run *before* the game's HUD only if the game exposes that (generally it doesn't; ReShade also sees the final image).

### Cited Findings
- **Releases:** ReShade 6.8.0 was released August 2, 2026. The add-on API (since 5.0) is only enabled in the separate "full add-on support" build, which is **unsigned**.
- **Multiplayer:** depth information is automatically disabled in multiplayer "to prevent exploitation".
- The homepage says nothing about anti-cheat.
- — [reshade.me](https://reshade.me/)
- The ReShade developer has said ReShade and similar post-processing programs fall under the "GAMEHACK" category because they hook into the game. ReShade is "whitelisted by most major anti-cheating software" only for specific releases (forum claim). — [reshade.me forum: MMO cheat detections](https://reshade.me/forum/troubleshooting/3011-reshade-triggers-mmo-cheat-detections)
- **Blocks and bans:**
  - PUBG's BattlEye blocked ReShade, and Squad banned it (2018). — [PC Gamer](https://www.pcgamer.com/pubg-banned-over-1-million-players-in-january-new-anti-cheat-measures-block-reshade); [reshade.me forum](https://reshade.me/forum/general-discussion/3974-reshade-blocked-pubg-and-squad-more-to-follow)
  - A BF1 anti-cheat update blocked ReShade. — [EA forums](https://forums.ea.com/discussions/battlefield-franchise-discussion-en/cant-use-reshade-with-the-new-anti-cheat-update/6826706)
  - Roblox ToS prohibits client modification. — [Roblox DevForum](https://devforum.roblox.com/t/can-you-get-banned-for-using-reshade-on-roblox/793199/20)
- **Cost:** CAS via ReShade on a Vega 64 sat between LumaSharpen and AdaptiveSharpen in cost (2019). — [TechSpot RIS vs Freestyle vs ReShade](https://www.techspot.com/review/1884-amd-ris-vs-nvidia-freestyle-vs-reshade)

### Inferences
- **ReShade's real advantage** over a capture app is that it runs inside the game's frame. It has no capture latency, can use depth in single-player, and its SMAA/CAS see the frame at render resolution.
- **For AAA single-player titles** (the user's stated target), ReShade with CAS or LumaSharpen plus optionally SMAA is a valid user-side complement to Framegen. The overlay would then capture the already-sharpened image.
- **Avoid it in online or anti-cheat games**, especially the unsigned add-on build.
- **NVIDIA's own sharpening is the safer driver-level alternative.** The NVIDIA App/driver "Image Scaling" sharpen slider and Freestyle filters are not injection from the game's point of view. Exact anti-cheat status was not researched.

### Gaps
- No 2025–2026 authoritative list of anti-cheat systems that allow or block ReShade.
- No ms measurements of ReShade SMAA/CAS on RTX 30-series laptops.

## 7. Interplay with frame generation: upscale before or after generation?

### Takeaway
No official Lossless Scaling statement on internal ordering was found. Evidence points to frame generation outputting at display resolution after scaling, and LS separately offers an LSFG "Resolution Scale" that downscales flow input for speed. For the user's pipeline, the sensible order is:

**capture at low internal res -> flow on the low-res frame -> upscale/sharpen each REAL frame once -> warp/blend at output res.**

Upscale cost is then paid once per real frame (30x/s), not once per presented frame (120x/s).

### Cited Findings
- **LS evidence on ordering:**
  - LS frame generation and upscaling can be used separately or together. — [Lossless Scaling Steam page](https://store.steampowered.com/app/993090?l=romanian)
  - A Steam user notes LSFG "will always generate frames in the resolution of your screen and not your in-game resolution". Another user only *suspected* it interpolates before upscaling (speculation). — [Steam discussion](https://steamcommunity.com/app/993090/discussions/0/4418677017727367960)
  - A beta added an LSFG "Resolution Scale" option that downscales input frames before LSFG processing, to improve performance. — [Steam discussion](https://steamcommunity.com/app/993090/discussions/0/4633735454895672328/)
- **Capture caveat:** scaling without frame generation can cause unstable WGC/DXGI frame capture and dropped frames. Workarounds are disabling VRR or enabling frame generation. — [LS community FAQ](https://sageinfinity.github.io/docs/FAQ/scalers)
- **Pipeline placement rules from NIS and FSR docs:**
  - Spatial upscale and sharpen run after tone mapping.
  - Noise and grain-like content goes after upscaling, so it isn't amplified.
  - Bloom and motion blur go before sharpening.
  — [NVIDIA NIS GitHub](https://github.com/NVIDIAGameWorks/NVIDIAImageScaling); [AMD FSR 1](https://gpuopen.com/fidelityfx-superresolution/)

### Inferences
- **Why upscale real frames before warping, in the user's pipeline:**
  1. The flow net already runs at 1/4 res, so it can take the *low-res* capture directly. Flow cost drops further if the game renders at 900p or 720p.
  2. The spatial upscaler or sharpener runs once per real frame. At 30 fps real and 4x mode that is 4x fewer passes than upscaling every presented frame.
  3. The warp then works on upscaled real frames, so generated frames inherit the upscale "for free" and real and generated frames look consistent. Mismatched sharpness between real and generated frames would show as flicker at 120 Hz.
- **Sharpening after the warp** amplifies warp and occlusion artifacts in generated frames, so it should not be applied post-generation. Light RCAS/CAS on real frames before warping is safer.
- **Cost at output resolution.** The warp already runs at the presented output size, 1080p, so upscaling first adds no warp cost when the game itself runs at 1080p. If the game runs at 900p in a window, capture and flow get cheaper and the upscale adds about 0.3–0.6 ms (estimate, see section 3). The net GPU effect can be *positive*, because the game shades about 30% fewer pixels at 900p vs 1080p. That headroom matters on a 1400 MHz-capped laptop GPU.
- **Latency.** A single-frame upscale adds only its own execution time to the existing ~1-frame interpolation latency. A temporal accumulator adds no extra frame of latency if it only uses history.
- **WGC sizing.** WGC captures the window's actual size, so the game must run windowed or borderless at the lower internal resolution. The overlay must then cover the full 1080p display; LS's "resize before scaling" mode does exactly this. Exclusive fullscreen at a lower resolution would change the display mode and isn't compatible with an overlay approach.

### Gaps
- No developer statement on LS's exact internal ordering, or on whether LS applies upscaling to generated frames or only to real frames.
- No measurements of WGC capture cost or latency vs captured window size on Optimus laptops.
