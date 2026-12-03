# DLSS and NVIDIA image-quality features on an RTX 3050 6GB Laptop GPU (Ampere), as of November 2026

Scope: what the user's Lenovo LOQ (RTX 3050 6GB Laptop, Optimus with the Intel iGPU driving a 1080p 144 Hz panel, GPU capped at 1400 MHz) can actually use. Short answer: **DLSS Super Resolution, DLAA, Ray Reconstruction and the transformer models (DLSS 4 Model K and DLSS 4.5 Models M/L) all work on RTX 30.** Only the frame-generation parts need RTX 40/50. The user's statement "dlss right idt we can" is wrong for upscaling and anti-aliasing.

## Which DLSS components, versions and presets work on RTX 30, and what does the transformer model cost?

### Takeaway
RTX 30 gets DLSS Super Resolution, DLAA and Ray Reconstruction, including the DLSS 4 transformer (Model K) and the DLSS 4.5 second-gen transformer (Models M and L). It does NOT get Frame Generation, Multi Frame Generation, Dynamic MFG or 6X. NVIDIA itself says M and L cost noticeably more on RTX 20/30 (no FP8), so Model K is the sensible default on a 3050. Measured RTX 30 losses moving from K to 4.5 run from roughly 10% to 26%.

### Cited Findings
- DLSS 4.5 second-gen transformer Super Resolution is "available on all GeForce RTX GPUs", RTX 20 and 30 included, in 400+ titles. Dynamic Multi Frame Generation and 6X MFG are RTX 50 only. Announced at CES on Jan 6, 2026. — [NVIDIA GeForce News, DLSS 4.5](https://www.nvidia.com/en-my/geforce/news/dlss-4-5-dynamic-multi-frame-gen-6x-2nd-gen-transformer-super-res)
- Model meanings: **Model M** is optimized for Super Resolution Performance mode, **Model L** for 4K Ultra Performance, and **Model K** is the DLSS 4.0 transformer. The "Recommended" preset maps Performance to M, Ultra Performance to L, and everything else (Quality, Balanced, DLAA) to K. M and L also work in Quality, Balanced and DLAA. — [NVIDIA GeForce News, DLSS 4.5](https://www.nvidia.com/en-my/geforce/news/dlss-4-5-dynamic-multi-frame-gen-6x-2nd-gen-transformer-super-res)
- NVIDIA quote: "GeForce RTX 20 and 30 Series GPUs lack native FP8 support, so Models M and L carry a heavier performance impact for these GPUs." NVIDIA suggests those users may prefer to stay on Model K. On RTX 40/50, FP8 doubles inference throughput. — [NVIDIA GeForce News, DLSS 4.5](https://www.nvidia.com/en-my/geforce/news/dlss-4-5-dynamic-multi-frame-gen-6x-2nd-gen-transformer-super-res)
- RTX 20/30 feature list (article dated Aug 10, 2026). They get Super Resolution (CNN and first-gen transformer), DLSS 4.5 second-gen Super Resolution with higher overhead, Ray Reconstruction and DLAA. They do not get Frame Generation, the updated FG model, MFG, Dynamic MFG or 6X. — [iTechGuides, DLSS 4.5 on RTX 20/30](https://www.itechguides.com/dlss-4-5-on-older-rtx-gpus-what-rtx-20-and-30-series-cards-can-use/)
- RTX 3090 cost of DLSS 4.5 relative to 4.0 (K):
  - Cyberpunk 2077, 4K Quality: 19% slower. 4K Balanced or Performance: 15% slower.
  - Mafia: The Old Country, 4K: 10–17% slower.
  - Horizon Zero Dawn Remastered, 4K: 17–26% slower.
  - In one configuration, DLSS 4.5 Quality was slower than native.

  Data compiled from TechSpot testing. — [iTechGuides](https://www.itechguides.com/dlss-4-5-on-older-rtx-gpus-what-rtx-20-and-30-series-cards-can-use/); see also [TechSpot DLSS 4.5 vs 4.0](https://www.techspot.com/article/3080-nvidia-dlss-45-vs-40/)
- Community tests report 20–25% lower performance on RTX 30 cards in selected titles going from DLSS 4.0 to 4.5. NVIDIA developer guidance keeps presets J/K as the default for DLAA, Quality and Balanced, and M for Performance. — [3DTested](https://www.3dtested.com/pc-components/gpus/community-tests-confirm-dlss-4-5-yields-20-percent-performance-loss-on-older-rtx-30-and-20-series-gpus-compared-to-dlss-4-0-nvidia-warnings-ring-true-following-rollout)
- RTX 3060 (desktop), Borderlands 4, Jan 14, 2026. 1080p DLSS 4.0 Quality ran above 60 fps, while 1080p DLSS 4.5 Preset M ran 30–40 fps. The author concludes "DLSS 4.0 is still the best choice for RTX 3060 users across all tested resolutions." The article's mode labels are partly inconsistent. — [NoobFeed](https://www.noobfeed.com/hardware/rtx3060-borderlands-4-dlss-comparison)
- Contradicting data point: PC Gamer found the DLSS 4.5 hit on an RTX 3060 Ti "very small", but that test was heavily limited by path tracing. — [PC Gamer DLSS 4.5 test](https://www.pcgamer.com/hardware/graphics-cards/ive-put-nvidias-new-dlss-4-5-to-the-test-heres-how-to-enable-it-yourself-and-whether-you-should) (via search summary)
- An NVIDIA representative (Jacob Freeman) reportedly said the 4.5 model is about 5x more compute-intensive. This is secondhand. — search summary citing [Wccftech](https://wccftech.com/early-dlss-4-5-testing-reveals-drastically-crisper-details-but-older-gen-rtx-gpus-take-nearly-20-performance-hit/) (page returned 403, not verified directly)
- Older NVIDIA DLSS programming guide (SR v310.1.0, Jan 2025). It names CNN models as presets A–F and the transformer as preset J. The extracted transformer execution-time row for the **RTX 3060 Ti** reads 0.79 / 1.38 / 3.15 / 12.58 ms, and for the RTX 3090 0.52 / 0.92 / 2.08 / 8.33 ms. The column headers did not survive extraction (likely 1080p / 1440p / 4K / 8K output), and the 3060 Ti row was partly garbled. — [NVIDIA DLSS Programming Guide 310.1.0 (PDF)](https://raw.githubusercontent.com/NVIDIA/DLSS/d489595a8c5cb19c7a8d770b0cb5bc198cc99018/doc/DLSS_Programming_Guide_Release.pdf)
- The ray-tracing denoiser (Ray Reconstruction) is available to all RTX GPUs, RTX 30 included. — [iTechGuides](https://www.itechguides.com/dlss-4-5-on-older-rtx-gpus-what-rtx-20-and-30-series-cards-can-use/)

### Inferences
- **Recommendation for the 3050:** use Model K (DLSS 4 transformer) in Quality or Balanced at 1080p output, or DLAA if there is GPU headroom. Leave M and L off unless a test in a specific game shows the cost is acceptable. At 1080p, Model M on a desktop 3060 roughly halved fps in one test, and a 1400 MHz-capped 3050 Laptop has far fewer tensor cores than a desktop 3060 (spec comparison, not sourced here).
- Rough estimate of K's cost on this GPU: the 3060 Ti transformer figure of about 0.8 ms at 1080p output (if the column is 1080p), scaled for a much smaller, clock-capped GPU, suggests very roughly 1.5–2.5 ms per frame. This is an unmeasured extrapolation. At the user's 30–40 fps (25–33 ms frames), that is about 5–8% of the frame. Since DLSS Quality renders at 67% scale (about 44% of the pixels), net fps should still rise versus native 1080p in GPU-bound games.
- The user can measure the real cost themselves: compare fps in a fixed scene with DLAA K vs native TAA, and Quality K vs Quality CNN.
- Any DLSS cost competes for the same GPU as the user's own frame-generation app (TensorRT flow net plus warp). Upscaling lowers the game's render cost, which should leave more headroom for their 30 to 120 interpolation.

### Gaps
- No published execution-time table for the RTX 3050 Laptop or 3050 desktop for the K, M or L models. The current 84-page programming guide (Mar 2026) was fetched but its PDF text could not be extracted.
- No direct transformer (K) vs CNN fps comparison on a 3050 or 3060 was found in this session.
- Ray Reconstruction cost on the 3050 is unknown, and so is whether RR's transformer upgrade carries the same FP8 penalty.

## DLSS overrides: NVIDIA App DLSS Override, DLSS Swapper / DLL swap, NVIDIA Profile Inspector

### Takeaway
The NVIDIA App's DLSS Override works on RTX 30 for model presets (K, M, L, or Recommended) and for Super Resolution mode. That includes forcing DLAA or a custom render scale from 33% to 100% in any game that already has DLSS. It is NVIDIA's official driver-level route. The Frame Generation overrides are RTX 40/50 only.

### Cited Findings
- **Overrides in the NVIDIA App.** The Transformer Model Upgrade covers Super Resolution, Ray Reconstruction and DLAA, and is open to "all GeForce RTX users". The Frame Generation model upgrade needs RTX 40/50, and the Multi Frame Generation override needs RTX 50. The DLAA and Ultra Performance mode override sets the internal resolution in games without native support. Requirements: Game Ready Driver 572.16+ and NVIDIA App 11.0.2.312+. Revert with "Use the 3D application setting". — [NVIDIA support article 5620](https://nvidia.custhelp.com/app/answers/detail/a_id/5620)
- **Custom scaling.** NVIDIA App 11.0.3 added a custom DLSS Super Resolution scale from 33% (Ultra Performance) to 100% (DLAA), under Graphics > Driver Settings > DLSS Override – Super Resolution > Custom. — [NVIDIA App update news](https://www.nvidia.com/en-us//geforce/news/nvidia-app-update-g-assist-new-dlss-override-and-more); [TweakTown](https://www.tweaktown.com/news/104097/nvidia-app-now-lets-you-fine-tune-dlss-4s-new-super-resolution-for-optimal-performance/index.html)
- A user reported that the actual internal resolution can differ by a few pixels from the nominal percentage. This is anecdotal. — [Reddit r/nvidia (RTX 3060 Laptop user)](https://reddit.birdcat.cafe/r/nvidia/comments/1jts9sp/finding_new_custom_dlss_levels/mlwym4r/?context=3)
- **How-to:**
  1. In the NVIDIA App, go to Graphics > Program Settings (pick the game) > Driver Settings.
  2. Set "DLSS Override – Model Presets" to Recommended, K, M or L, and optionally "DLSS Override – Super Resolution Mode" to DLAA, Ultra Performance or Custom.
  3. Click Apply, relaunch the game, and turn DLSS on in the game's menu.
  4. Verify with Alt+Z > Statistics > Statistics View > DLSS.

  — [iTechGuides](https://www.itechguides.com/dlss-4-5-on-older-rtx-gpus-what-rtx-20-and-30-series-cards-can-use/); [NVIDIA DLSS 4.5 news](https://www.nvidia.com/en-my/geforce/news/dlss-4-5-dynamic-multi-frame-gen-6x-2nd-gen-transformer-super-res)
- The overrides target games "that have yet to update to DLSS 4 or add native support", tracked on NVIDIA's RTX Games and Apps list. — [NVIDIA support 5620](https://nvidia.custhelp.com/app/answers/detail/a_id/5620)
- NVIDIA's support page does not mention anti-cheat or online-game restrictions. — [NVIDIA support 5620](https://nvidia.custhelp.com/app/answers/detail/a_id/5620)

### Inferences
- The override is applied by the NVIDIA driver and app, not by editing game files. It is therefore the lowest-risk way to get Model K or DLAA in COD and AC.
- Swapping `nvngx_dlss.dll` by hand or with DLSS Swapper modifies game files. That is a plausible anti-cheat or file-integrity flag in online titles such as COD (shared executable for campaign and multiplayer). The NVIDIA App override makes DLL swapping unnecessary for RTX 30 users, because it already exposes K, M and L.
- The Alt+Z statistics check only works if the NVIDIA overlay is on. On a laptop where the game runs on the dGPU, it should work. Not verified on Optimus.

### Gaps
- Found no source on how the anti-cheat in COD (Ricochet) treats DLSS Swapper or Profile Inspector edits. That risk is unconfirmed either way.
- NVIDIA Profile Inspector was not covered by any source found this session, including its preset-forcing flags.
- Found no list of exactly which games are eligible for the NVIDIA App override (an allowlist vs any DLSS 2+ game).

## DLDSR on an Optimus laptop with an iGPU-driven panel

### Takeaway
DSR, DLDSR and NIS need the NVIDIA GPU wired directly to the display. On a standard Optimus laptop in Hybrid mode, where the Intel iGPU drives the internal 1080p panel, the DSR or DLDSR factors do not appear in the NVIDIA Control Panel. They can appear with a MUX switch set to dGPU-only (discrete) mode, or on an external monitor wired to the dGPU. Whether this LOQ model has a MUX was not confirmed.

### Cited Findings
- NVIDIA forum answer: DSR needs the GPU wired directly to the display. "On most modern laptops this is not the case since they work in a hybrid way where the integrated graphics unit of the CPU will do most rendering". Using an external monitor or a discrete-only mode can expose the option. — [NVIDIA Developer Forums, DSR on my laptop GPU](https://forums.developer.nvidia.com/t/dsr-on-my-laptop-gpu/248787)
- ASUS ROG forum: NVIDIA's explanation was that DSR needs Advanced Optimus. "DSR and NIS in order to work needs the dGPU to be directly connected to the monitor", achievable by disabling the iGPU with a MUX switch or by using an external monitor. One user with a MUX still lacked DSR, while another with a plain MUX laptop (MSI) had both DSR and DLDSR. — [ROG forum thread](https://rog-forum.asus.com/t5/rog-strix-series/dsr-factors-option-missing-in-nvidia-control-panel-asus-scar-18/td-p/974952)
- Lenovo Vantage exposes GPU working modes, including a dGPU mode that needs a restart, on Legion models. — [Lenovo Legion user guide, GPU Mode](https://download.lenovo.com/manual/legion7_16_7/user_guide/en/explore_GPUMode.html)
- A LOQ 15IRX9 (RTX 3050) owner believes the model has a MUX switch but gives no confirmed Vantage path. — [Arch Linux forum](https://bbs.archlinux.org/viewtopic.php?id=309970) (via search summary)
- A LOQ owner on Tom's Hardware uses dGPU-only mode, at the cost of about 2 hours of battery life. — [Tom's Hardware forum](https://forums.tomshardware.com/threads/laptop-freezes-when-switching-from-dgpu-to-igpu-mux-switch.3872515)
- On a LOQ 15APH8, a user had restart problems in "Dedicated GPU" BIOS mode. This report is from Linux. — [CachyOS forum](https://discuss.cachyos.org/t/having-issues-with-dedicated-gpu-lenovo-loq-15aph8/38739.md)

### Inferences
- **How DLDSR works:** the game renders at a higher resolution (for example 1.78x or 2.25x the pixel count), then an AI-assisted downscale brings it back to native. The "DLDSR + DLSS" combo combines a 2.25x DLDSR target (2880x1620 on a 1080p panel) with DLSS Performance (about 1440x810 internal). That gives better anti-aliasing than native at roughly native cost. This description is from general knowledge, not a source fetched this session.
- For this user, DLDSR is only reachable after switching Lenovo Vantage (or BIOS) to dGPU-only mode, if the LOQ has a MUX. Their capture-and-overlay frame-generation app would then also run with the NVIDIA GPU driving the panel. That changes their Optimus copy path and should be re-tested.
- Without a MUX, a practical equivalent is "DLSS override to DLAA" (100% scale) through the NVIDIA App. That gives AI anti-aliasing at native resolution without needing DLDSR.

### Gaps
- No official NVIDIA statement found on DLDSR availability under Optimus. All evidence is forum-level.
- Found no measured DLDSR downscale cost (ms) on Ampere laptops.
- No source confirms that the user's exact LOQ SKU has a MUX or Advanced Optimus. The user should check Lenovo Vantage for a "GPU Working Mode" with a dGPU option.

## NIS, RTX Video Super Resolution, RTX HDR, RTX Dynamic Vibrance

### Takeaway
RTX HDR and RTX Dynamic Vibrance are NVIDIA App game filters that need RTX 20 or newer (tensor cores), so RTX 30 qualifies. RTX HDR is only useful on an HDR display, and the user's 1080p 144 Hz panel is probably SDR (unverified). Filter cost is only anecdotal (15–25% fps in one report). Like DSR, NIS is reported to need the dGPU wired directly to the display.

### Cited Findings
- RTX HDR converts SDR games to HDR in real time. It and RTX Dynamic Vibrance both need an RTX 20 Series or newer GPU because they use tensor cores, and can be set per game (RTX HDR also has a global switch). — [PC Gamer](https://pcgamer.com/nvidias-game-filter-for-rtx-gpus-lets-you-enable-hdr-in-games-that-never-supported-it); [TweakTown](https://www.tweaktown.com/news/96343/rtx-hdr-and-dynamic-vibrance-use-ai-to-dramatically-improve-the-look-of-thousands-games/index.html)
- A Reddit user reported a 15–25% average fps loss from the overlay-based filters such as RTX HDR. This is anecdotal. No official NVIDIA figure was found. — [Reddit r/nvidia](https://reddit.birdcat.cafe/r/nvidia/comments/1jt9ip5/enhancing_nonhdr_games_rtx_hdr_vs_nvtruehdr/mlx6oc8/?context=3)
- NIS needs the dGPU directly connected to the display, per the same ROG forum report as DSR. — [ROG forum](https://rog-forum.asus.com/t5/rog-strix-series/dsr-factors-option-missing-in-nvidia-control-panel-asus-scar-18/td-p/974952)
- NVIDIA introduced "DLSS Smooth Motion" (driver-level frame generation) alongside a more efficient RTX Video Super Resolution model. — [Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/nvidia-introduces-dlss-smooth-motion-dlss-override-improved-model-for-rtx-video-super-resolution-reduces-vsr-power-consumption-by-30-percent)

### Inferences
- RTX Dynamic Vibrance (an AI saturation and contrast filter) is the one filter likely to help on an SDR panel. Given the anecdotal 15–25% cost, it competes with the user's 30–40 fps budget, so measure it before keeping it.
- RTX Video Super Resolution and RTX Video HDR apply to video playback in browsers and players, not to games (general knowledge, no source fetched). They are irrelevant for gaming here.
- DLSS Smooth Motion is NVIDIA's own driver frame generation. From general knowledge it is RTX 40/50 only, so the user's own frame-generation app remains their only option on RTX 30. The exact GPU requirement was not verified this session.

### Gaps
- Not confirmed whether NVIDIA App game filters work on Optimus laptops when the iGPU drives the panel.
- No measured RTX HDR or Dynamic Vibrance cost in ms.
- No source fetched for RTX Video SR being video-only, or for the Smooth Motion GPU requirement.

## 6 GB VRAM interactions

### Takeaway
DLSS upscaling lowers the resolution of most render targets, so it generally reduces VRAM use. The DLSS model itself uses some VRAM, and the 4.5 models reportedly use much more on RTX 20/30. DLDSR raises render resolution and therefore VRAM use. No authoritative per-model MB numbers were obtained.

### Cited Findings
- Per a Wccftech comparison (via search summary), RTX 20/30 cards needed about 87–103% more VRAM for the DLSS 4.5 model than for 4.0, versus 40–53% more on RTX 40/50. The baseline in MB was not obtained, and the page returned 403. — [Wccftech](https://wccftech.com/early-dlss-4-5-testing-reveals-drastically-crisper-details-but-older-gen-rtx-gpus-take-nearly-20-performance-hit/)
- AC Black Flag Resynced's minimum spec is 1080p 30 fps at Low with DLSS, XeSS or FSR on Balanced. — [Tech4Gamers](https://tech4gamers.com/assassins-creed-black-flag-resynced-rtx-4090-for-4k-60fps/)

### Inferences
- On a 6 GB card in a heavy game such as AC Black Flag Resynced, DLSS Quality or Balanced with Model K should both lower VRAM pressure and raise fps compared to native. That headroom matters because the user's own app also allocates GPU memory (TensorRT engine plus buffers).
- DLDSR at 2.25x combined with DLSS Performance keeps the internal render close to native. However, it raises the output-resolution buffers (post-processing, UI, DLSS output at 2880x1620), which is risky on 6 GB.
- Prefer K over M or L to avoid the reported 4.5 VRAM increase.

### Gaps
- Absolute DLSS VRAM figures (MB) per model and output resolution are in the NVIDIA programming guide but could not be extracted this session.

## DLSS support in the user's games

### Takeaway
Assassin's Creed Black Flag Resynced (July 9, 2026) and Call of Duty: Black Ops 7 (Nov 14, 2025) both ship with DLSS Super Resolution. The Super Resolution and DLAA parts work on the 3050, and the NVIDIA App override can push AC to Model K and DLAA. Minecraft Java has no official DLSS, only community mods on the experimental Vulkan backend.

### Cited Findings
- **AC Black Flag Resynced** launched July 9, 2026 with DLSS Super Resolution, DLSS MFG, ray-traced reflections and GI, and an NVIDIA App upgrade path to DLSS 4.5. It also supports FSR 4 and XeSS 3. — [DSOGaming benchmarks](https://dsogaming.com/articles/assassins-creed-black-flag-resynced-4k-ray-tracing-dlss-4-5-benchmarks/) (via search summary); [OC3D](https://overclock3d.net/news/software/heres-what-you-need-to-know-about-assassins-creed-black-flag-resynced/)
- Ray tracing is mandatory in every PC configuration of AC Black Flag Resynced. The game has a built-in benchmark tool and an unlocked framerate. — [PCGH](https://www.pcgameshardware.de/Assassins-Creed-Black-Flag-Resynced-Spiel-77564/News/PC-Systemanforderungen-Specs-Raytracing-Minimum-Empfohlen-1527714/); [OC3D](https://overclock3d.net/news/software/heres-what-you-need-to-know-about-assassins-creed-black-flag-resynced/)
- DSOGaming found an upscaler to be the best way to gain performance in AC Black Flag Resynced, ahead of lowering in-game settings. — [DSOGaming](https://dsogaming.com/articles/assassins-creed-black-flag-resynced-4k-ray-tracing-dlss-4-5-benchmarks/) (via search summary)
- **COD Black Ops 7** launched Nov 14, 2025 with DLSS 4 (Super Resolution, Frame Generation, MFG) and Reflex. The recommended GPU is the RTX 3060. Ray tracing (reflections) is only available in Multiplayer and Zombies, not in the campaign. — [TweakTown](https://www.tweaktown.com/news/108850/nvidia-dlss-4-support-comes-to-call-of-duty-black-ops-7-assetto-corsa-rally-and-more/index.html); [NVIDIA Game Ready Driver news](https://nvidia.com/en-us/geforce/news/call-of-duty-black-ops-7-geforce-game-ready-driver); [DSOGaming](https://www.dsogaming.com/pc-performance-analyses/call-of-duty-black-ops-7-dlss-4-ray-tracing-benchmarks/)
- **Minecraft Java**: no official DLSS. Community mods exist, all needing Minecraft's experimental Vulkan backend:
  - BlockFrame DLSS: DLSS Super Resolution and DLAA for MC 26.2.
  - Upscaled: DLSS SR or FSR 3.1. It notes that Minecraft "does not provide the complete temporal input set" DLSS expects.
  - Genesis: Neural Rendering: alpha, with DLSS SR and DLSS FG (FG would need RTX 40+).

  — [BlockFrame DLSS (CurseForge)](https://www.curseforge.com/minecraft/mc-mods/blockframe-dlss); [Upscaled (CurseForge)](https://www.curseforge.com/minecraft/mc-mods/upscaled); [Genesis (CurseForge)](https://www.curseforge.com/minecraft/mc-mods/genesis-neural-rendering)
- Iris (the Java shader loader) developers say the mod's future is uncertain as Java's rendering code changes for Vibrant Visuals and Vulkan. — search summary citing [Sportskeeda](https://sportskeeda.com/minecraft/vibrant-visuals-minecraft-java-edition-might-bad-news-third-party-shaders)

### Inferences
- **COD campaign:** turn on DLSS Quality (or DLAA if fps allows) in-game, and set the NVIDIA App override to Model K. In-game Frame Generation will be greyed out on RTX 30.
- **AC Black Flag Resynced:** mandatory RT makes it heavy on a 3050. DLSS Balanced or Quality with Model K is the main lever. Ray Reconstruction would help if the game exposes it, but that is unconfirmed.
- **Minecraft:** Java shader packs on Iris (OpenGL) cannot use these DLSS mods, which need Vulkan. So "Minecraft with shaders" most likely gets no DLSS, unless the user switches to the Bedrock RTX path or a Vulkan DLSS mod. Bedrock's RTX ray-tracing mode has supported DLSS since 2020 (general knowledge, not verified this session).

### Gaps
- Which COD campaign the user plays was not specified. Black Ops 7 was assumed. Older COD titles (Modern Warfare II/III, Black Ops 6) also have DLSS, but that was not verified this session.
- Whether AC Black Flag Resynced exposes Ray Reconstruction or native DLAA was not confirmed.
- Not found whether the NVIDIA App override is allowed for COD Black Ops 7, which already ships DLSS 4, or whether the game is on the override list.
- No measured 3050 Laptop fps for either game.
