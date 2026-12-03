# Improving generated-frame quality in a capture-based frame generator (no engine data), as of Nov 2026

Scope: Framegen (WGC capture, 1080p, 30-40 fps base, 1.42M-param IFNet-style net at 1/4 res, TRT fp16 ~1 ms, CUDA backward warp + mask blend, 2x/3x/4x, RTX 3050 Laptop, ~1-2 ms extra budget).
Research budget: ~19 tool calls. Several primary sources (losslessscaling.com returned HTTP 403, a USPTO PDF and an ICLR 2026 PDF were image-only) could not be read; this is flagged in Gaps.

## 1. What Lossless Scaling, AMD AFMF 2/2.1 and NVIDIA Smooth Motion do to keep quality up without engine data

### Takeaway
None of the three vendors publishes its algorithm. What is documented: (a) explicit fallbacks (AFMF 2.1 "Fast Motion Response" repeats the last real frame instead of a bad generated one; LSFG 3 turns FG off below 10 fps base), (b) "better overlay/text handling" claims without method, (c) cost cuts by running flow at reduced internal resolution (LSFG "Resolution Scale"). Reviewers consistently find UI/HUD warping is the main weakness of all no-engine-data FG, getting much worse at 4x.

### Cited Findings
- **LSFG 3 (Jan 2025)**: built on a "new, efficient architecture" with claimed improvements in quality, performance and latency; developer claims 40% lower GPU load at X2 vs LSFG 2 non-performance mode and >45% at higher multipliers; unlocked multiplier up to X20 — [Tom's Hardware](https://www.tomshardware.com/video-games/pc-gaming/lossless-scaling-3-update-touts-greatly-improved-latency-and-performance-universal-frame-gen-tool-boasts-24-percent-reduced-latency); [Notebookcheck](https://www.notebookcheck.net/Lossless-Scaling-3-launches-with-up-to-20x-frame-generation-mode.945883.0.html)
- Independent test (CptTombstone, reported by Tom's Hardware) found LSFG 3 average latency ~24% lower than LSFG 2 — [Tom's Hardware](https://www.tomshardware.com/video-games/pc-gaming/lossless-scaling-3-update-touts-greatly-improved-latency-and-performance-universal-frame-gen-tool-boasts-24-percent-reduced-latency)
- LSFG "Resolution Scale" (the internal resolution the frame-gen runs at) is the main knob to cut GPU load; 90% roughly equals the old LSFG 2 "Performance" mode. Developer guidance: minimum 30 fps base at 1080p, 40+ preferred, 60 ideal — [Steam announcement via search summary](https://steamcommunity.com/app/993090/discussions/0/598515385949554915); [Tom's Hardware](https://www.tomshardware.com/video-games/pc-gaming/lossless-scaling-3-update-touts-greatly-improved-latency-and-performance-universal-frame-gen-tool-boasts-24-percent-reduced-latency)
- **LSFG Adaptive FG (v3.1, Mar 2025)**: targets a fixed output fps with fractional multipliers; developer says GPU load may increase and image quality may be "slightly lower" than fixed mode, since most displayed frames are generated; FG is disabled if base fps drops below 10 to avoid artifacts on loading screens — [losslessscaling.com AFG page](https://losslessscaling.com/adaptive-frame-generation/); beta testers reported more artifacts than LSFG 3.0 in some cases — [r/losslessscaling 3.1 beta thread](https://reddit.birdcat.cafe/r/losslessscaling/comments/1j3e3m2/official_discussion_lossless_scaling_31_beta/mgdcoy5/?context=3)
- LSFG 2.0 (older, 2024) claimed "noticeable reduction" in motion ghosting, edge distortion and blur vs 1.0; UI ghosting was the main criticism of 1.0 — [Wccftech](https://wccftech.com/lossless-scaling-universal-frame-generation-2-0-out-now-improves-efficiency-noticeably-reduces-artifacts/)
- Digital Foundry's LSFG analysis (via secondary summary): UI "relatively stable" at 2x/3x, subtitle morphing imperfect, at 4x names/health bars warp because there is no UI/world separation — [video summary](https://youtubesummary.com/summary/8w_Hqngky0s); Digital Trends found 4x UI artifacts "impossible to ignore" — [Digital Trends](https://digitaltrends.com/computing/lossless-scaling-4x-frame-generation-first-look); screen-edge and HUD distortion noted — [Tech4Gamers](https://tech4gamers.com/lossless-scaling-is-it-good-or-just-another-gimmick/)
- DSOGaming (LSFG 3.0): X2 has fewer artifacts than before; X3/X4 have frame pacing issues; "nowhere close" to DLSS 3/FSR 3 quality — [DSOGaming](https://www.dsogaming.com/articles/weve-tried-lossless-scaling-3-0-with-multi-frame-generation)
- **AMD AFMF 2.1 (driver 25.3.1, Mar 2025)**: AMD claims reduced ghosting, restored detail, and better handling of on-screen text overlays — [Overclock3D](https://overclock3d.net/news/software/radeon-boosts-image-quality-with-amd-fluid-motion-frames-2-1/); [CG Channel](https://cgchannel.com/2025/03/amd-launches-fsr-4-afmf-2-1-ris-2-0)
- AFMF "Fast Motion Response": in fast scenes, a repeat-frame mode repeats the last real frame instead of producing a blurry/artifact-prone one; user selects a quality vs smoothness compromise — [Igor'sLAB](https://www.igorslab.de/en/amd-expands-afmf-2-1-with-fast-motion-response-finally-an-answer-to-fast-game-scenes/); [Club386](https://www.club386.com/?p=119477)
- AFMF still shows HUD artifacts on fast camera turns (anecdotal, War Thunder) — [r/AyyMD](https://reddit.birdcat.cafe/r/AyyMD/comments/1jgn1cu/afmf_21_tastes_so_good)
- **NVIDIA Smooth Motion (2025)**: driver-level, 1 generated frame per pair in DX11/DX12 games; no motion vectors, so lower quality than DLSS FG; subtitles/UI can distort, 30 fps cutscenes show more flaws; launched on RTX 50, later extended to RTX 40 — [TechSpot](https://www.techspot.com/news/106625-nvidia-answer-amd-fluid-motion-frames-works-all.html); [PC Gamer](https://www.pcgamer.com/hardware/graphics-cards/rtx-40-series-graphics-cards-can-now-enable-frame-generation-in-unsupported-games-via-the-drivers-up-to-a-44-percent-fps-improvement-in-my-initial-tests); [Appuals](https://appuals.com/nvidia-plan-on-driver-based-frame-gen)

### Inferences
- The one concretely documented quality trick across vendors is **confidence-gated fallback to the nearest real frame** (AFMF Fast Motion Response, LSFG <10 fps cut-off). Framegen already outputs a clean frame at scene cuts; extending that to a per-frame "motion too large / low confidence → repeat nearest real frame (or reduce multiplier)" is cheap (~0 ms) and directly matches what AMD ships.
- LSFG's "Resolution Scale" is the same idea as Framegen's 1/4-res flow; there is no evidence LSFG runs flow at higher than ~quarter res, so Framegen is not structurally behind on flow resolution.
- Every reviewer singles out 4x UI warping. Since Framegen supports 4x from 30 fps, HUD handling (Section 2) is likely the highest-visibility fix.

### Gaps
- No primary technical description of LSFG 3's network, AFMF's overlay detection, or Smooth Motion's flow (losslessscaling.com/lsfg-3 returned 403; vendors publish no internals).
- No Digital Foundry primary source fetched (secondary summaries only). No 2026 updates to LSFG/AFMF/Smooth Motion were found in searches.

## 2. Static HUD/overlay handling: detecting static UI regions and not warping them

### Takeaway
The best documented approach without engine data is a **static-pixel mask built over several past frames** (pixels unchanged across widely spaced frames), **dilated and feathered**, then used to **paste the UI from the nearest real frame over the generated frame**. Engine-integrated FG (FSR 3) instead uses a HUD-less buffer, which a capture app cannot have. No peer-reviewed paper specifically on this was found; the best sources are a Qualcomm patent and vendor docs.

### Cited Findings
- **Qualcomm patent US11587208B2 "High quality UI elements with frame extrapolation"** (filed May 2021, granted Feb 2023): mask built by pairwise comparison of past frames to find unchanged pixels; example uses three frames ~50 frames apart (N-1, N-51, N-101), combined by median (average or recency-weighting also allowed); mask is expanded to cover distorted content around the UI; edges softened by blur → intensity boost → blur → stronger boost to make alpha; alpha-masked UI from the latest real frame (N-1) is composited over the generated frame; mask need not update at full frame rate because UI stays static — [Google Patents](https://patents.google.com/patent/US11587208B2/en). (No numeric thresholds given.)
- Older display patent US8421922: excludes an OSD region from motion-compensated frame-rate conversion via a mask — [USPTO](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8421922)
- AMD FidelityFX Frame Interpolation offers three UI paths: per-present UI callback, separate UI texture composited by the swapchain, or a HUD-less color surface "used during frame interpolation to detect the UI and avoid distortion on UI elements" — [GPUOpen FidelityFX FI docs](https://gpuopen.com/manuals/fidelityfx_sdk2/techniques/frame-interpolation/)
- Apple MetalFX (WWDC25) lists composited, offscreen and every-frame UI techniques for interpolation — [Apple WWDC25](https://developer.apple.com/videos/play/wwdc2025/211/)
- Failure modes in the wild: FSR 3.1 2x drawing the HUD into generated frames (doubled hearts/icons) — [Hookshot issue #1588](https://github.com/NotRexed/Hookshot/issues/1588); an over-eager HUD mask covering 98-99% of the image (so nearly no interpolation), fixed down to ~1.6-1.8% coverage — [bloodborne_pc PR #2](https://github.com/AwesomeObserver/bloodborne_pc/pull/2)

### Inferences
- Proposed Framegen implementation (cost estimate is my inference, not measured): keep a per-pixel "static count" at 1/4 or 1/2 res, incremented when |I_t − I_{t−1}| < small threshold and reset otherwise, plus a slow check against a frame ~1 s old (patent's widely-spaced-frame idea, which rejects pixels that are only briefly still, e.g. sky). Threshold count → binary mask → dilate 1-2 px → blur for alpha → in `fused_warp.cu`, `out = lerp(generated, nearest_real, alpha)`. At 1/4 res this is a few hundred KB of memory traffic: likely well under 0.1 ms on a 3050.
- Better-than-patent variant for interpolation (both endpoints known): use pixels static between I0 and I1 (the two real frames) *and* historically static; for those pixels output I1 (or I0 for t<0.5). This fixes the "wobble" without hurting moving content, because the generated frame's content there equals the real frame anyway.
- Guard against the bloodborne_pc failure: cap mask coverage (e.g. if >30% of pixels are "static", the camera is likely still and the mask is unnecessary — falling back to normal interpolation is harmless there) and log coverage % as a numeric gate.
- Semi-transparent HUD over moving background (compass bars, minimaps) is not "static pixels"; the patent approach will not catch it. A learned approach (train the net with synthetic HUD overlays composited onto game clips, with the loss forcing the HUD region to be unwarped) could teach the net to predict ~zero flow on overlays; cost 0 ms at inference, training-only. This is speculative; no source tested it.

### Gaps
- No academic paper with measured gains for static-UI masks in captured gameplay was found. No public thresholds from LSFG/AFMF.

## 3. Network/model improvements for real-time interpolation at low cost

### Takeaway
RIFE development effectively stopped at 4.25/4.26 (Sept 2024; 4.25 is the recommended default, 4.26 newest; 4.17 added FILM's Gram/style loss). The RIFE author explicitly says PSNR doesn't track perceived quality, so recent RIFE versions are tuned perceptually. The known cheap levers: native timestep conditioning (RIFE v4 and IFRNet support arbitrary t), privileged/flow distillation during training, perceptual (Gram/LPIPS-style) loss terms, and more flow-refinement blocks. Heavier models (EMA-VFI, AMT, diffusion VFI) exceed the budget.

### Cited Findings
- Practical-RIFE versions: 4.26 (2024-09-21), 4.25 (2024-09-19, "more flow blocks", anime "significantly improved", recommended default), 4.25.lite (2024-10-20), 4.22 (2024-08-08) + lite, 4.17 (2024-05-24, adds **Gram loss from FILM**) + lite; training code released for 4.0/4.12/4.15/4.18/4.25 "for reference only"; README states improving PSNR "is not consistent with subjective perception"; scale 0.5 recommended for 4K — [Practical-RIFE GitHub](https://github.com/hzwer/Practical-RIFE)
- RIFE (ECCV 2022): IFNet trained with **privileged distillation** (teacher sees the ground-truth middle frame) for stability/quality; supports **arbitrary-timestep interpolation via a temporal encoding input**; 4-27x faster than SuperSlomo/DAIN — [arXiv 2011.06294](https://arxiv.org/abs/2011.06294)
- IFRNet (CVPR 2022): single encoder-decoder that jointly refines bilateral intermediate flow and an intermediate feature (no separate refinement net); **task-oriented flow distillation** loss and feature-space geometry consistency loss — [arXiv 2205.14620](https://arxiv.org/abs/2205.14620); about 0.2 dB better than RIFE on Vimeo90K with half the parameters (per search snippet of the paper) — [IFRNet PDF](https://arxiv.org/pdf/2205.14620)
- AMT-S beats IFRNet-B by +0.17 dB on Vimeo90K with 60% of its FLOPs/params — [AMT CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Li_AMT_All-Pairs_Multi-Field_Transforms_for_Efficient_Frame_Interpolation_CVPR_2023_paper.pdf); EMA-VFI reported 36.23 dB Vimeo90K — [BMVC 2023 poster table](https://bmvc2022.mpi-inf.mpg.de/BMVC2023/0179_poster.pdf) (these use all-pairs correlation/attention: heavier than IFNet).
- "Velocity disambiguation" (ECCV 2024) argues t-conditioned models are ambiguous about speed/direction and proposes distance indexing; benchmarks RIFE, IFRNet, AMT-S, EMA-VFI — [arXiv 2311.08007](https://arxiv.org/pdf/2311.08007)
- 2025-2026 trend is toward large-motion diffusion/transformer VFI (EDEN, Hierarchical Flow Diffusion CVPR 2025; RDVFI ICLR 2026 claims ">50x" over a Wan baseline but is far heavier than lightweight nets; SPEED one-step pixel diffusion 2026) — [AceVFI survey list](https://github.com/CMLab-Korea/Awesome-Video-Frame-Interpolation); [ICLR 2026 RDVFI](https://proceedings.iclr.cc/paper_files/paper/2026/file/1a1f7aeb1f9bd9052cfd11181430b806-Paper-Conference.pdf); [SPEED arXiv 2607.15585](https://arxiv.org/pdf/2607.15585). **FLAG: all far beyond 1-2 ms on a 3050.**
- KAIST (late 2025) real-time game frame generation reports 1080p in 24 ms / 1.8 GB and states motion vectors alone are insufficient; uses image context for large motion and disocclusion — [KAIST SGVR paper](https://sgvr.kaist.ac.kr/wp-content/uploads/2025/11/paper-1.pdf). **FLAG: ~10x over budget, and uses engine MVs.**

### Inferences
- **Timestep conditioning (high value for 3x/4x, ~0 ms):** If Framegen currently scales a t=0.5 flow linearly for t=1/3, 1/4 etc., switching to a t-input model (RIFE v4 style: append t as a constant channel) lets the net learn non-linear occlusion/mask behaviour per t. Cost is one extra input channel: negligible. Requires retraining with random t sampled from X4K1000FPS (which has many in-between frames, ideal for this). Gain unmeasured for Framegen; expect it mainly at 3x/4x.
- **Run the net once per in-between t vs once per pair:** a t-conditioned net must run per generated frame (3 runs at 4x ≈ 3 ms at ~1 ms each), which may break the ~3 ms budget. Cheaper hybrid: run the full net at t=0.5 and a tiny last block (or only the mask head) per t. Measure.
- **Privileged distillation and Gram/perceptual loss (training-only, 0 ms):** RIFE added Gram loss in 4.17 and says PSNR is not the target. Expect PSNR flat or −0.1 to −0.3 dB but sharper texture; must be judged with LPIPS/FLIP (Section 5), not PSNR alone.
- **Extra flow block / 1/2-res refinement only where needed:** RIFE 4.25 gained by adding flow blocks. For Framegen, a final IFBlock at 1/2 res costs roughly 4x a 1/4-res block's pixels; given ½-res full flow measured 17 ms, a single small refinement block at ½ res might fit in ~1 ms but this needs measurement. A cheaper option: a sparse/tiled ½-res refinement only on tiles where mask uncertainty or warp error is high.
- Distilling from a large teacher (e.g. RIFE 4.25 or EMA-VFI outputs on game footage as pseudo-targets) is a training-only cost; no source measured the gain for a 1.4M-param student.

### Gaps
- No public PSNR/LPIPS/runtime table for RIFE 4.18-4.26 or the lite models; Practical-RIFE publishes none.
- Could not read the velocity-disambiguation runtime table (garbled) or IFRNet param/runtime figures directly; GMFSS and UPR-Net numbers not obtained.
- No 2025-2026 lightweight (<2 ms at 1080p on laptop GPU) VFI paper was found that clearly beats RIFE-lite class models.

## 4. Disocclusion and fast-motion artifact reduction

### Takeaway
Classic options are bidirectional backward warping with a learned occlusion/blend mask (what Framegen already does), forward splatting with softmax/occlusion weighting (better occlusion ordering, but holes and extra cost), and confidence-gated fallback. For a 1-2 ms budget the cheapest high-value items are a per-pixel consistency check feeding the blend and a global fallback when motion is too large.

### Cited Findings
- Softmax splatting (CVPR 2020): differentiable forward warping where a softmax over an importance metric resolves many-to-one mappings (occlusion) without depth; author notes splatting gives slight blurriness offset by a synthesis net — [arXiv 2003.05534](https://arxiv.org/pdf/2003.05534); survey: backward warping is the widely adopted approach but needs intermediate flows that are hard to estimate since the target frame is unknown — [AceVFI survey arXiv 2506.01061](https://arxiv.org/pdf/2506.01061)
- Forward splatting leaves small holes from occlusions and divergent flow; backward warping is dense but needs approximate backward flow; a hybrid uses forward splatting with occlusion importance plus backward-warped images to compute the occlusion mask — [Efficient Feature Extraction for High-res VFI, arXiv 2211.14005](https://arxiv.org/pdf/2211.14005)
- AFMF "Fast Motion Response" repeats the last real frame in fast motion rather than generating an artifact-prone frame — [Igor'sLAB](https://www.igorslab.de/en/amd-expands-afmf-2-1-with-fast-motion-response-finally-an-answer-to-fast-game-scenes/)
- TimeLens-XL decomposes large motion into a sequence of small motions (event camera input, 27 fps at 720p on RTX 3090) — [TimeLens-XL](https://openimaginglab.github.io/TimeLens-XL/). FLAG: needs event data, heavy.
- Large motion, occlusion, lighting change and non-linear motion remain the key open VFI challenges (2025 survey) — [Awesome-VFI / AceVFI](https://github.com/CMLab-Korea/Awesome-Video-Frame-Interpolation)

### Inferences
- **Forward-backward flow consistency (cheap, ~0.05-0.2 ms est.):** Framegen predicts F_t→0 and F_t→1. A per-pixel photometric check |warp(I0) − warp(I1)| at 1/4 res is almost free in `fused_warp.cu`; where the two warps disagree strongly, bias the blend toward the side the mask prefers or toward the nearest-in-time real frame (less smear, slight judder locally). Training the mask head with this error as an input is another option.
- **Global confidence fallback (0 ms):** compute mean flow magnitude (already available) and mean warp disagreement; above a threshold, drop the multiplier (4x→2x) or show nearest real frame, like AFMF. Framegen already has an automatic multiplier, so this is mostly a new input signal. Gate it numerically (frames affected per minute, PSNR on the fallback frames).
- **Previous-frame context (I_{-1}) for motion priors:** using last pair's flow as an initialization of the coarsest block could help fast pans at 4x from 30 fps (acceleration-aware). Cost: one extra input of 2-4 channels at 1/4 res: small. No source measured this for a RIFE-like net; treat as an experiment.
- Softmax splatting would need a scatter (atomics) kernel at 1080p; likely ~0.5-1 ms extra and holes need filling. Rank lower than the above.

### Gaps
- No measured runtime for softmax splatting at 1080p on a laptop GPU; no game-specific disocclusion study without engine data found.

## 5. Evaluation: PSNR vs perceptual metrics; how reviewers judge FG artifacts

### Takeaway
PSNR rewards blur; the RIFE author explicitly abandoned it as the main target. FLIP (NVIDIA) is designed for rendered images and models "flipping" between images, which suits frame-by-frame FG review; LPIPS is the standard perceptual VFI metric. Reviewers (Digital Foundry, DSOGaming, Digital Trends) judge UI stability, subtitle morphing, edge distortion, ghosting and frame pacing, mostly at slowed playback and at higher multipliers.

### Cited Findings
- Practical-RIFE: "improving the PSNR index is not consistent with subjective perception" — [Practical-RIFE](https://github.com/hzwer/Practical-RIFE)
- FLIP (HPG 2020): full-reference metric approximating the difference a viewer sees when alternating two images; models color and edge differences from human vision; LDR only (HDR-FLIP separate); doesn't model masking so may overestimate; authors recommend the **mean FLIP** value as a single number; `pip install flip-evaluator` — [NVIDIA Research FLIP](https://research.nvidia.com/publication/flip); [PyPI flip-evaluator](https://pypi.org/project/flip-evaluator/1.5.6/)
- Reviewer criteria: UI stability, subtitle morphing, 4x name/health-bar warping — [DF summary](https://youtubesummary.com/summary/8w_Hqngky0s); X3/X4 frame pacing — [DSOGaming](https://www.dsogaming.com/articles/weve-tried-lossless-scaling-3-0-with-multi-frame-generation); ghosting, edge distortion, blur — [Wccftech](https://wccftech.com/lossless-scaling-universal-frame-generation-2-0-out-now-improves-efficiency-noticeably-reduces-artifacts/); 30 fps cutscene flaws and subtitle distortion — [TechSpot](https://www.techspot.com/news/106625-nvidia-answer-amd-fluid-motion-frames-works-all.html)

### Inferences
- Add to Framegen's eval script: per-frame mean FLIP and LPIPS alongside PSNR on every middle frame of the held-out clips; plus **region metrics**: PSNR/FLIP inside a HUD mask and inside a "large motion" mask (flow magnitude top 10%), and the 1st-percentile (worst) frame score, since reviewers notice the worst frames, not the mean.
- For 3x/4x, evaluate on X4K1000FPS-style or high-fps game captures where true t=1/4, 1/2, 3/4 frames exist (capture a game at 120 fps, drop to 30, compare generated vs real).
- Accept a perceptual-loss model if LPIPS/FLIP improve even with ~0.1-0.3 dB PSNR loss (threshold is a suggestion, not sourced).

### Gaps
- No source found applying FLIP/LPIPS/VMAF specifically to driver-level FG comparison; no temporal (flicker) metric study for FG found. VMAF not researched.

## 6. Ranking by expected gain per ms (synthesis for Framegen)

### Takeaway
The cheapest, most visible wins are HUD/static-pixel masking and confidence-gated fallback (both ~0-0.1 ms, directly matching vendor practice and reviewer complaints), then training-only changes (timestep conditioning, distillation, perceptual loss) at 0 ms inference, then small architecture additions (½-res refinement block, consistency input) needing measurement. Splatting and modern large models are over budget.

### Cited Findings
- Static UI mask + composite from real frame — [Qualcomm US11587208B2](https://patents.google.com/patent/US11587208B2/en)
- Repeat-real-frame fallback in fast motion — [Igor'sLAB on AFMF 2.1](https://www.igorslab.de/en/amd-expands-afmf-2-1-with-fast-motion-response-finally-an-answer-to-fast-game-scenes/)
- Timestep input, privileged distillation — [RIFE arXiv](https://arxiv.org/abs/2011.06294); Gram loss, more flow blocks — [Practical-RIFE](https://github.com/hzwer/Practical-RIFE); task-oriented flow distillation — [IFRNet](https://arxiv.org/abs/2205.14620)
- Splatting tradeoffs — [SoftSplat](https://arxiv.org/pdf/2003.05534); [arXiv 2211.14005](https://arxiv.org/pdf/2211.14005)

### Inferences
Ranked list (costs are estimates for an RTX 3050 Laptop at 1080p; all need measuring per the project's numeric-gate rule):

| # | Technique | Est. extra cost | Expected gain (unmeasured) | Notes |
|---|---|---|---|---|
| 1 | Static-pixel HUD mask (I0/I1 equal + historically static), dilate+feather, composite nearest real frame | <0.1 ms | Large on HUD wobble, invisible to whole-frame PSNR | Cap coverage; log mask % |
| 2 | Confidence fallback: large mean flow / high warp disagreement → nearest real frame or lower multiplier | ~0 ms | Removes worst frames at 4x/fast pans | Extends existing cut handling and auto multiplier |
| 3 | Per-pixel bidirectional photometric consistency to bias blend | ~0.05-0.2 ms | Less smear at disocclusion | Can be an input to mask head |
| 4 | Timestep-conditioned model (t channel), trained with random t on X4K | ~0 ms if run once; up to +1 ms per extra t at 4x | Better 3x/4x in-betweens | Consider shared trunk + per-t head |
| 5 | Privileged/teacher distillation (RIFE 4.25 or EMA-VFI as teacher on game clips) | 0 ms (training) | Typically a few 0.1 dB in the literature for small students | Unmeasured for 1.4M net |
| 6 | Gram/LPIPS loss term | 0 ms (training) | Sharper thin detail; PSNR may drop slightly | Judge by FLIP/LPIPS |
| 7 | Synthetic HUD-overlay augmentation in training | 0 ms (training) | Teaches near-zero flow on overlays incl. semi-transparent | Speculative |
| 8 | Extra flow block / ½-res refinement on uncertain tiles only | ~0.5-1.5 ms (est.) | Thin details, small fast objects | Full ½-res measured 17 ms, so must be sparse |
| 9 | Previous-pair flow as init (I_{-1} context) | ~0.1-0.3 ms | Fast pans at 4x | Experimental |
| 10 | Softmax splatting | ~0.5-1+ ms + hole fill | Better occlusion ordering | Lower priority |
| — | EMA-VFI/AMT/diffusion VFI, KAIST 24 ms method | ≫2 ms | — | **Over budget** |

### Gaps
- None of the per-technique costs/gains above are measured on Framegen's hardware; they are planning estimates only. No source gives quantitative gain (dB/LPIPS) of HUD masking or fallback in capture-based FG.
