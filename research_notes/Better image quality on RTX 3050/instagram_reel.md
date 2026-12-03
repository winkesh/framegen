# Instagram reel Dfw-Tx7DMld: "Free Frame Gen For Your Old Graphics Card" (Zack Shutt), fact-check for an RTX 3050 6GB Laptop

How the reel was accessed: WebFetch of the post page and its `/embed/captioned/` page returned the caption, creator, like count and comments. The 62.5 s video itself was watched in the built-in browser pane without logging in. The video was paused at about 1.5 s steps and the burned-in subtitles and on-screen graphics were read from screenshots. **Only fragments of the spoken audio were captured (the subtitle words visible at each sampled moment), not a full transcript.** Any wording below that joins those fragments into a sentence is marked as inferred. A web search for the post ID "Dfw-Tx7DMld" returned nothing relevant.

## What is the reel about (creator, caption, hashtags, tool named)?

### Takeaway
The reel by verified creator @zackshutt (Zack Shutt), posted 15 Nov 2026, promotes **ANR FG (Apex Neural Rendering Frame Generation)**. ANR FG is a free beta from a company called **Apex Compute**, published on GitHub as `apex-compute/ANR`. The reel pitches it as a vendor-neutral "answer to DLSS" frame generation that runs on RTX 20/30/40/50, GTX 16, AMD RX 5000 and newer, Intel Arc, and the Steam Deck, and claims it is faster than DLSS FG. The reel is about **frame generation**, not image-quality upscaling.

### Cited Findings
- Creator handle: **zackshutt** (verified, display name "Zack Shutt"). Caption, verbatim and in full: "Free Frame Gen For Your Old Graphics Card". No hashtags. Image alt text: "Video by Zack Shutt on November 15, 2026". Audio: "Original audio". About 33.6K likes and 520–521 comments at retrieval (16 Nov 2026, about 7 hours after posting) — [Instagram post](https://www.instagram.com/p/Dfw-Tx7DMld/); [embed page](https://www.instagram.com/p/Dfw-Tx7DMld/embed/captioned/)
- Video length: 62.5 s, read from the HTML video element's duration in the browser — [Instagram post](https://www.instagram.com/p/Dfw-Tx7DMld/)
- On-screen subtitle fragments and graphics, by timestamp (directly observed) — [Instagram post](https://www.instagram.com/p/Dfw-Tx7DMld/):
  - 0.5–3.5 s: "YOUR OLD", "FREE UPGRADE AND", "NVIDIA." over a graphic of a GPU.
  - 8–11 s: an **"apex compute" logo**, "THAT'S RIGHT, A", "JUST PUT", "BETA CALLED ANR,". Screenshot of a GitHub repo card: "apex-compute/ANR — Apex Neural Rendering (ANR) by Apex Compute".
  - 12.5–15.5 s: "ANSWER TO DLSS,", "EXCEPT IT'S NOT", "LOCKED TO NVIDIA" over game footage.
  - 17–21.5 s: on-screen support list "NVIDIA GeForce RTX 20, 30, 40 and 50 series, and GTX 16 series", "AMD Radeon RX 5000, 6000, 7000 and 9000 series, and Steam Deck", "Intel Arc A and B series". Subtitles "IT RUNS ON", "FROM 2019,", "ON INTEL, EVEN", "ON THE STEAM DECK." with Steam Deck footage.
  - 23–27.5 s: "AND DLSS WON'T", "AN RTX CARD.", "PRETTY COOL.", "BEATS DLSS."
  - 29–32 s: **benchmark table** headed "Measurement / ANR FG / DLSS FG": "2X, per generated frame 1.01 ms vs 1.26 ms", "4X, mean per generated frame 0.61 ms vs 0.82 ms", "GPU memory 214 MB vs 562 MB". Subtitles "ON A 5090", "FRAME FASTER, AND", "IT USES LESS".
  - 33.5–39.5 s: "IT'S A BETA", "NOW IT ONLY", "GENERATION,", an "NVIDIA DLSS 5" graphic, "IS, NVIDIA ONLY", "GIVES ITS BEST".
  - 41–48.5 s: images of RTX 50-series and GTX 1660 boxes. Subtitles "WHO BUY", "AND THESE GUYS", "TO A CARD", "FOR FREE.", "GTX 1660 OWNERS,", "THIS ONE'S".
  - 50–55 s: "AND BY THE WAY,", "NUMBERS,", "TESTER SAYS IT", "SLOWER THAN DLSS". Shown tweet from **@mpr_reviews (Mostly Positive Reviews)**, dated "2 days ago": "I've tested it briefly in Cyberpunk, and it's slightly slower than DLSS FG on my 5070 Ti."
  - 56–62 s: "SO YOU MAY", "FOR YOURSELF.", "CHECK ON NVIDIA,", "CANNOT", "RIGHT NOW."
- No other tools appear in the reel (no DLSS override, DLDSR, Lossless Scaling, ReShade or NVIDIA App settings). OptiScaler is not shown on screen, but ANR's own README says ANR FG is built on it (see the next question) — [Instagram post](https://www.instagram.com/p/Dfw-Tx7DMld/); [apex-compute/ANR README](https://github.com/apex-compute/ANR)
- Visible comments are mostly "will it work on my card?" questions: GTX 1060, 1080, 1050 Ti, RX 580, GT 710, a 4050 laptop and a 4070 laptop. Others:
  - not.amiy: it "worked well" but "slows down my pc" and refresh "feels laggy".
  - raif.zilic: "just use mfg unlocker, this one is still buggy as hell."
  - evmcgev: asks whether it runs alongside DLSS.
  - No replies from zackshutt are visible.
  — [Instagram post](https://www.instagram.com/p/Dfw-Tx7DMld/)

### Inferences
- From the fragments, the narration is roughly: "A free upgrade for your old GPU... Apex Compute just put out a beta called ANR, an answer to DLSS that isn't locked to NVIDIA. It runs on cards from 2019, on Intel, even on the Steam Deck. DLSS frame gen needs a newer RTX card. ANR beats DLSS in ms per frame on a 5090 and uses less memory. It's a beta that currently only does frame generation (SR/RR later). NVIDIA keeps its best for new-card buyers, while GTX 1660 owners get this for free. But a tester says it is slower than DLSS, so check for yourself." **This is a reconstruction from subtitle fragments and is inferred, not a verbatim transcript.**
- The reel is aimed at frame rate (frame gen), not image quality. The only part relevant to the user's "better image quality" goal is ANR's announced but not yet released **ANR SR** (super resolution).

### Gaps
- No full audio transcript; words between the sampled 1.5 s points are missing.
- Instagram's "Load more comments" was not expanded (it needs login), so only about 12 of the roughly 520 comments were read.
- Could not check whether the creator posted the same tip on YouTube or TikTok. Web searches for "Zack Shutt" and frame gen returned nothing relevant.

## Is the technique real, what does it do, does it work on an RTX 30 laptop (RTX 3050 6GB), and what are the risks?

### Takeaway
ANR FG is real, free and public. It is a beta frame generator that **plugs in through OptiScaler (DLL replacement) and takes over the game's own DLSS Frame Generation path**. It therefore needs a game that already offers DLSS FG. It is not a Lossless-Scaling-style capture overlay. The RTX 30 series is officially listed. The "faster than DLSS FG" figures are the vendor's own, measured on an RTX 5090 at 4K, and one independent tester reported it slightly slower. The beta is 3–4 days old and has many open crash, ghosting and HUD-jitter issues, and there is no RTX 3050 report yet. For the user it is an alternative to their own app only in DLSS-FG games, and it does nothing for image quality today.

### Cited Findings
- The repo `apex-compute/ANR` lists ANR FG (frame generation) as "beta", ANR SR (super resolution) and ANR RR (ray-reconstruction denoiser) as beta "soon", and the source code as "coming soon". About 2.2k stars, 37 forks, 18 commits. Current release tag: `FG-V.B18` — [apex-compute/ANR README](https://github.com/apex-compute/ANR)
- **How it installs:** ANR FG ships as a package built on **OptiScaler** (GPL-3.0). `anr-fg-full` is for games without OptiScaler and `anr-fg-addon` for games that already have it. Install with `install.cmd` (Windows) or `install.sh` (Linux/Proton, which needs a `dxgi` or `winmm` DLL override), then **turn on frame generation in the game, choosing the NVIDIA option** — [apex-compute/ANR README](https://github.com/apex-compute/ANR)
- Supported hardware per the README: GeForce RTX 20/30/40/50 and GTX 16, Radeon RX 5000–9000 and Steam Deck, Intel Arc A/B. Windows 10/11 and Linux/SteamOS via Proton. The website adds Apple M1+ on macOS 26+ — [apex-compute/ANR README](https://github.com/apex-compute/ANR); [Apex Compute neural rendering page](https://apexcompute.com/neural-rendering)
- **Vendor benchmarks (RTX 5090, 3840×2160):** 2X: ANR FG 1.01 ms vs DLSS FG 1.26 ms per generated frame. 4X mean: 0.61 ms vs 0.82 ms. GPU memory: 214 MB vs 562 MB. Network weights: 0.17 MB. Apple M2 Max: 4.26 ms (1080p) and 15.66 ms (4K) per generated frame at 2X — [Apex Compute neural rendering page](https://apexcompute.com/neural-rendering)
- **Vendor quality claims vs DLSS FG:** PSNR 33.84 vs 31.22 dB at 2X (about +2.6–2.7 dB across 2X–6X). ColorVideoVDP about +0.5 JOD. CGVQM-5 96.59 vs 93.66 at 2X. Comparison against "NVIDIA SDK 310.9.16", with The Last of Us Part II captures among the images. The page does not describe the method or how the network works (motion vectors, depth) — [Apex Compute neural rendering page](https://apexcompute.com/neural-rendering)
- **Independent counterpoint shown in the reel:** @mpr_reviews said ANR FG is "slightly slower than DLSS FG" in Cyberpunk on an RTX 5070 Ti. This was seen only as a screenshot in the reel; the original tweet was not retrieved — [Instagram post](https://www.instagram.com/p/Dfw-Tx7DMld/)
- **Open GitHub issues (23, all filed 12–15 Nov 2026):**
  - "Extremely choppy FG framerate" (#64)
  - No added smoothness in DOOM: The Dark Ages (#62)
  - D3D12 pipeline-creation failures on an RTX 4070 Laptop (#60)
  - Crash in `sl.dlss_g.dll` in MSFS 2020 on a GTX 1660 Ti (#58)
  - "Trojan Threat blocked when download the zip" (#57)
  - Garbled image in No Man's Sky, Vulkan on an RX 6700 XT (#55)
  - Ghosting in FF XVI, Stalker 2, screen edges and object shadows (#51, #50, #17, #7)
  - Full system freeze in Like a Dragon: Infinite Wealth (Xid 109) on an RTX 3080 under Linux (#46)
  - "No Flip metering" (#45)
  - HUD/minimap and world-space UI jitter in Crimson Desert and others (#24, #27)
  - Motion jitter when looking around (#26)
  - Test-kit crash on CPUs without AVX2 (#63)
  - No RTX 3050/3060 reports, and no anti-cheat issue filed.
  — [apex-compute/ANR issues](https://github.com/apex-compute/ANR/issues)
- **Alternative named in the comments, "MFG Unlocker":** press coverage says Universal MFG Unlocker enables NVIDIA's own DLSS Frame Generation on RTX 20/30, including multi frame gen on RTX 30. Version 1.5.0 brings "Preset C" to the RTX 30 series, and RTX 30 cards may not gain as much as newer GPUs — [TweakTown](https://www.tweaktown.com/news/114084/rtx-30-series-gpus-get-faster-dlss-frame-generation-preset-through-an-update-to-mfg-unlocker/index.html) (summarized from search snippets; the page returned HTTP 403 when fetched); [NoobFeed](https://www.noobfeed.com/hardware/rtx-gpu-dlss-5-preset-c-frame-generation); [NoobFeed](https://www.noobfeed.com/hardware/dlss-frame-generation-rtx-30-series-mods)
- **Other free and paid frame-gen routes for old GPUs mentioned in coverage:**
  - DLSS Enabler / DLSS Enabler Manager: FSR-based multi frame gen on GTX 10 through RX 7000.
  - Lossless Scaling: paid (about $5–7), capture-based, works on any GPU.
  — [NoobFeed](https://www.noobfeed.com/hardware/dlss-enabler-multi-frame-gen-nvidia-amd-gpu); [TechRadar](https://www.techradar.com/computing/computing-components/cant-afford-a-fancy-new-graphics-card-heres-how-to-turn-your-outdated-gpu-into-a-frame-gen-machine-for-less-than-the-price-of-a-6-piece-chicken-nugget-meal); [Tech Insider](https://tech-insider.org/lossless-scaling-setup-2026)

### Inferences
- **Mechanism (inferred):** The README says to pick the "NVIDIA" frame-gen option in game, and a crash trace lands in `sl.dlss_g.dll`. ANR FG therefore most likely replaces the DLSS-G (Streamline) frame-gen backend through OptiScaler and reuses the game's motion vectors and depth. It should work only in games that expose DLSS FG (or that OptiScaler can route), not in arbitrary games. That differs from the user's own capture-and-overlay app, which works in any game but has no engine motion vectors.
- **RTX 3050 6GB Laptop:** Ampere (RTX 30) is on the official support list. The vendor's 214 MB memory figure is measured at 4K on a 5090 and should be lower at 1080p. Per-frame cost on a 3050 laptop will be far above the 5090's 1 ms, since the M2 Max already takes 4.26 ms at 1080p, but no 3050 number has been published or reported. **Untested; the user would have to measure it.**
- **Risks:**
  - OptiScaler works by replacing a game DLL, the same class of change the user's project rules out for anti-cheat reasons. Using it in online or anti-cheat-protected games is inferred to carry ban risk, though no ANR-specific source says so.
  - It is a days-old beta with crashes and HUD jitter.
  - An antivirus flagged the zip in issue #57. This is unconfirmed; it may be a false positive, a common pattern for DLL-injection tools.
- **Image quality:** The reel offers nothing for image quality yet. ANR SR may matter later as an alternative upscaler. On an RTX 3050, DLSS SR (with a DLSS preset or version override) remains the available upscaler today.
- **Relevance to the user's own project (inferred):** ANR's claim of a 0.17 MB network beating DLSS FG by about 2.6 dB PSNR is a possible quality reference point. When the source code is published, the user could compare it against `ckpt_game/best.pt` on their own clips. The `nr-record` replay tool (D3D12/Vulkan DLSS-FG games) could also produce ground-truth comparison captures, though it needs an RTX 40/50 for DLSS-G replays.

### Gaps
- No independent benchmark on any RTX 30 GPU, laptop or desktop. The only independent data point is the @mpr_reviews 5070 Ti comment, seen secondhand in the reel.
- No ANR licence was found in the README, and the source code is not released, so its quality claims cannot yet be checked against the vendor's method.
- No game compatibility list. Whether ANR FG works in games that offer only FSR FG, or none at all, is not documented.
- Nothing found from Apex Compute on anti-cheat or online-game safety.
- The TweakTown article on MFG Unlocker could not be fetched (HTTP 403); its details come from search-result summaries only.

## Are there other sources (YouTube, Reddit, creator's other platforms) covering the same tip?

### Takeaway
I found no press, Reddit or YouTube coverage of ANR or Apex Compute through web search as of 16 Nov 2026. Search engines don't seem to have indexed it yet: the repo's issues date from 12–15 Nov 2026. The primary sources are the GitHub repo and the vendor page.

### Cited Findings
- Searches for "Apex Neural Rendering ANR frame generation beta" and "ANR FG OptiScaler RTX 30 apex compute" returned no ANR-related results. They returned only DLSS 5, Arm NFRU and MFG-Unlocker items — [WebSearch results, e.g. NVIDIA DLSS 5 research page](https://research.nvidia.com/labs/adlr/DLSS5/); [NoobFeed MFG Unlocker coverage](https://www.noobfeed.com/hardware/rtx-gpu-dlss-5-preset-c-frame-generation)
- Primary sources that exist: the GitHub repo (beta download, issues, test kit) and the vendor page (benchmarks, beta sign-up, Discord link) — [apex-compute/ANR](https://github.com/apex-compute/ANR); [Apex Compute neural rendering page](https://apexcompute.com/neural-rendering)
- Searches for Zack Shutt or "zackshutt" with frame generation returned nothing relevant — [WebSearch, no relevant hits]

### Inferences
- The tool and the reel are both only days old, so independent reviews from Digital Foundry, Hardware Unboxed or Reddit benchmarks probably don't exist yet or aren't indexed. The repo's 2.2k stars in about 4 days suggest fast uptake (inferred).

### Gaps
- Did not search Reddit, YouTube or Discord directly, since site search through the web tool returned nothing. Re-check in 1–2 weeks for independent RTX 30 laptop numbers.
