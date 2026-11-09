# Lowering RTX 3050 Laptop GPU heat at a capped frame rate (Lenovo LOQ 15, 83GS)

Scope note: the 83GS prefix is the **LOQ 15IAX9** (i5-12450HX + RTX 3050 6GB). Retail listings attributed to Lenovo spec sheets give this GPU **95 W TGP, 1732 MHz boost**, Dynamic Boost 2.0, and Advanced Optimus/MUX on some SKUs — [Villman listing](https://shop.villman.com/products/lenovo-loq-15iax9i-83fq000bph-15-6inch-fhd-ips-300nits-144hz-intel-core-i5-12450hx-8gb-ram-512gb-ssd-intel-arc-a530m-4gb-windows-11-home-copy); [Memoryzone 83GS004BVN](https://memoryzone.com.vn/laptop-gaming-lenovo-loq-15iax9-83gs004bvn); [EE UK support page (Dynamic Boost 2.0)](https://ee.co.uk/help/tech/device/Lenovo/LOQ15IAX9). The similar-looking **LOQ Essential 15IAX9E (83LK)** is a different SKU with a **65 W / 1432 MHz** RTX 3050 — [hoanghamobile 83LK00CVUS](https://hoanghamobile.com/laptop/lenovo-loq-15iax9e-83lk00cvus); [gadgetbytenepal](https://gadgetbytenepal.com/product/lenovo-loq-15-essential-gen9-intel-i5-12450hx-rtx-3050/). The user's telemetry (53-83 W) fits the 95 W part. The user should confirm the exact model on psref.lenovo.com.

Overall ranking (my synthesis, justified per section below). Ranked by expected heat cut at equal delivered fps, adjusted for risk and effort:
1. **V/F curve cap + undervolt** (MSI Afterburner flat curve, e.g. ~1500-1700 MHz at ~750-800 mV). Highest leverage, reversible, no warranty impact. Directly fixes the "2.0 GHz at 48% load" problem.
2. **Upscaling (DLSS Quality/Balanced) with the same fps cap.** About 20-30% GPU power cut in desktop tests at equal fps.
3. **Turn off Vantage "GPU Overclock"** (default +100 core/+200 mem on LOQ), if it is on. Free.
4. **Keep the frame cap tight and use a good limiter** (in-game or NVCP Max Frame Rate/RTSS). The user already does this, so the headroom here is small.
5. **Cooling: stand/rear lift, clean fans, repaste (PTM7950).** Cooler silicon also leaks less. Repaste voids warranty or carries a risk to it.
6. **nvidia-smi -lgc clock lock.** Works as a crude max-clock cap but doesn't lower voltage as well as a curve. Needs admin.
7. **Hybrid vs dGPU mode, Whisper Mode, Battery Boost.** Little or no reliable gain at a 60 fps cap, or not applicable.

---

## 1. Undervolting / V-F curve tuning on RTX 30 mobile (Afterburner, NVIDIA app, LOQ vBIOS)

### Takeaway
On RTX 30 laptops, Afterburner's curve editor works: laptop GPUs have their own vBIOS, and the curve is software-applied on top of it. A flat curve at ~1500-1700 MHz / ~750-800 mV is the standard Ampere-mobile recipe. One RTX 3050 laptop owner reported ~24 C cooler for a ~10% synthetic-score loss, then recovered most of that score. At a 60 fps cap with spare GPU headroom, the fps loss should be zero while voltage (and so energy per clock, roughly V^2) drops sharply. I found no controlled, LOQ-specific before/after table.

### Cited Findings
- NVIDIA laptop GPUs have an independent vBIOS that the system BIOS can't control. Software such as MSI Afterburner is the route to tune them — [forum answer via search summary, bios-mods.com](https://www.bios-mods.com/forum/showthread.php?pid=198746)
- A 95 W RTX 3050 laptop owner (r/GamingLaptops, Apr 2024) reported "temps are far cooler, around a 24 degree C difference" after an undervolt, with a ~500-point Time Spy graphics loss. After adjusting, the score went from 5,399 to 5,643, with temps "only slightly higher at times." The same user saw stock Turbo mode reach ~99 W. Exact curve points are not in the accessible snippet, and the page fetch failed (502), so this comes from the search snippet — [r/GamingLaptops: Time Spy test RTX 3050 laptop GPU](https://reddit.rtrace.io/r/GamingLaptops/comments/1c0i3lr/time_spy_test_rtx_3050_laptop_gpu)
- RTX 3060 laptop (105 W, Helios 300) undervolted to **1876 MHz @ 881 mV vs stock ~1880 MHz @ ~1000 mV**, the same clock at ~12% lower voltage — [techenclave thread / search summary](https://techenclave.com/t/do-you-undervolt-slightly-downclock-your-gpu/262477/11)
- RTX 3070 Mobile tweaking guide recipe: "Drag the point at 750mV to 1600MHz and apply," then flatten the curve (plateau from 750 mV onwards) — [LaptopWiki RTX 3070 Mobile Tweaking Guide](https://laptopwiki.eu/laptopwiki/guides/tweaking/rtx3070mtweaks) (page 403 on fetch; quoted via search snippet)
- Curve-flattening method: drag the 750 mV point to ~1500 MHz, then shift-select everything to the right and flatten, so the GPU never boosts past that voltage/clock — [Beyond3D forum (laptop GTX 1050 Ti, same method)](https://forum.beyond3d.com/threads/i-was-happier-with-my-laptops-gtx-1050ti-4gb-than-ill-ever-be-with-my-desktop-gtx-1060-3gb.62757)
- Stability is chip-dependent. One TechPowerUp user flattened at 775 mV/1700 MHz ("should work unless you are very unlucky with bin"), and another got a soft crash at 1705 MHz @ 775 mV — [TechPowerUp forum, via search](https://techpowerup.com/forums/goto/post?id=4602903)
- A cautionary RTX 3050 mobile case: after undervolting, FurMark 8xMSAA ran ~70 C / 1845 MHz / ~60 W, but FurMark 0xMSAA hit ~80 C / 1400-1500 MHz / 75 W (power limit). Replies said FurMark is unrepresentative and to test in real games, and Borderlands 3 then worked "perfectly with the undervolt" — [Tom's Hardware forum](https://forums.tomshardware.com/threads/after-undervolting-3050-lower-clockspeeds-result-in-much-higher-heat-compared-to-max-clock-is-there-a-way-to-make-it-cooler-throughout-the-curve.3768775)
- RTX 4060 laptop (Ada, for reference): 2250 MHz @ 0.825 V capped TGP at 68 W with "minimal loss of fps" (anecdote, no before/after table) — [forum comment via search summary](https://asustuf.gitbook.io/home/basics/performance-optimization/undervolting-gpu)
- Generic guide claims: undervolts save ~5-15 C and 10-20% power, and laptop GPU power falls ~10-25%. These are secondary guides without methodology, so treat them as indicative only — [Evetech](https://evezone.evetech.co.za/quick-bytes/how-to-undervolt-your-gpu-for-better-performance); [Deltia's Gaming](https://deltiasgaming.com/?p=297375)
- Physics: energy per clock is proportional to V^2, so a 20% voltage cut gives ~36% less energy per clock (0.8^2 = 0.64) — [Arm developer blog, Energy efficiency in GPU applications pt 1](https://developer.arm.com/community/arm-community-blogs/b/mobile-graphics-and-gaming-blog/posts/energy-efficiency-in-gpu-applications-part-1)
- LOQ-specific: Vantage on a LOQ 15IRX9 exposes a "GPU Overclock" toggle defaulting to **+100 MHz core / +200 MHz memory** (sliders up to +200/+400). +200 core artifacted, and the gain was described as measurable but not significant — [Hardware Canucks LOQ 15IRX9 mini-review](https://hardwarecanucks.com/forum/threads/lenovo-loq-15irx9-budget-gaming-laptop-mini-review.87128/page-2)
- A LaptopMedia review of the LOQ 15i Gen 9 mentions an "Undervolt Protection" BIOS option. The source doesn't say whether it affects the GPU, and it is most likely Intel CPU undervolt protection — [LaptopMedia LOQ 15i Gen 9 review (via search summary)](https://laptopmedia.com/review/lenovo-loq-15i-gen-9-review/)
- Lenovo Legion Toolkit (third-party, open source) lists LOQ support, with Custom Mode and a simple NVIDIA GPU overclock. Its authors say it doesn't replace Afterburner — [LenovoLegionToolkit mirror](https://gitverse.ru/alex_prodigy/LenovoLegionToolkit)

### Inferences
- **Why this is #1 for this user:** the telemetry shows ~2.0 GHz even at 48% load. With a 60 fps cap, the driver boosts to a high V/F point, finishes the frame, and idles ("race to idle" at maximum voltage). A flat curve at ~1500-1650 MHz @ ~750-800 mV (vs ~1.0 V at 2.0 GHz, per the 3060-mobile datapoint) raises utilization but cuts energy per clock by roughly (0.78/1.0)^2, about 40% less dynamic energy. Leakage also falls with lower V and T. As long as frame time stays under 16.7 ms, including the ~3 ms frame-gen work, delivered fps is unchanged. Rough budget: at 48-74% load at 2.0 GHz, the work needs ~1.0-1.5 GHz-equivalents, so a 1600-1700 MHz cap leaves margin. The 96%-load moments need a test (1% lows).
- 2.0 GHz is well above the 1732 MHz rated boost. That's normal GPU Boost behaviour, but if Vantage's +100 MHz overclock toggle is on, it adds clocks at the top of the curve, which is the least efficient part. Turn it off first and measure.
- Undervolt instability on NVIDIA usually shows as driver resets or game crashes, not hardware damage. It's reversible (reset Afterburner, don't "apply at startup" until it's stable). Afterburner needs an admin install, and Vantage's own GPU OC may conflict, so disable it.
- Expected fps loss at a 60 cap: ~0 if the cap still holds. The risk is 1% lows in heavy scenes, which the frame-gen app's 3 ms makes tighter.
- Testing note for the user's "measure, don't eyeball" rule: log with HWiNFO or `nvidia-smi --query-gpu=clocks.gr,power.draw,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active --format=csv -l 1`. Compare 10-min CoD runs, same scene, same cap, frame-gen on: stock vs curve. Report avg W, max C, avg fps, 1% low.

### Gaps
- No controlled LOQ 15IAX9 RTX 3050 undervolt test with W/C/fps at a fixed frame cap was found (Notebookcheck, Jarrod'sTech and Hardware Unboxed searches turned up nothing specific).
- I couldn't confirm whether current (2026) NVIDIA laptop drivers or the NVIDIA app restrict Afterburner's curve on GA107. No reports of blocking were found, but no 2026-dated confirmation either.
- The exact curve points behind the Reddit "24 C" result weren't accessible (page fetch failed).

---

## 2. Clock locking (nvidia-smi -lgc / Afterburner frequency cap) vs power limits; lower clock + high utilization vs race-to-idle

### Takeaway
At a capped fps, running slower at lower voltage beats racing to idle at high voltage. -lgc caps the maximum clock, and the driver then picks the lower curve voltage for that clock, so it helps. A custom undervolted curve helps more because it also drops voltage below stock for the same clock. Power limits (-pl) are generally not settable on GeForce laptops under Windows.

### Cited Findings
- nvidia-smi `-lgc` "can limit the clock speed and memory speed... but not lock it," despite the option names. Not all GPUs support `--lock-gpu-clocks`, and a driver update may enable it — [indii.org: Fix clock speed on NVIDIA GPU](https://indii.org/blog/fix-clock-speed-on-nvidia-gpu/)
- The man page excerpt says `-lgc` is supported on GeForce from Maxwell onward — [zenn.dev scrap](https://zenn.dev/mjun0812/scraps/e877638eb4f7ac)
- An NVIDIA forum reply says nvidia-smi is not a general overclocking utility and has limited support on GeForce — [NVIDIA developer forums (via search summary)](https://forums.developer.nvidia.com/t/stability-issues-with-gpu-inference-on-older-gpus-e-g-1080ti/279474)
- A Windows user says `nvidia-smi.exe -lgc min,max` limits clocks but "acts weird when min is not the same as max" — [Blur Busters forum / Reddit comment via search summary](https://forums.blurbusters.com/viewtopic.php?p=107705)
- `nvidia-smi -pl` (power limit) reportedly doesn't work on Windows laptops, and power-limit configuration was unsupported on a GTX 1060 laptop under Linux — [search summary of NVIDIA forum threads](https://forums.developer.nvidia.com/t/unable-to-run-an-rtx-4060-laptop-gpu-at-more-than-80w-on-linux/319804)
- One RTX 3070 laptop thread: an underclock offset lowered reported frequency but didn't change temperature. This is consistent with an offset not lowering voltage — [search summary, TechPowerUp](https://www.techpowerup.com/forums/threads/how-can-i-do-mobile-nvidia-gpu-undervolt.304286)
- Arm: when a GPU has idle time before vsync, the best policy is to lower the clock "as low as possible while still holding 60fps," because running faster forces higher voltage and power for the same fps — [Arm blog](https://developer.arm.com/community/arm-community-blogs/b/mobile-graphics-and-gaming-blog/posts/energy-efficiency-in-gpu-applications-part-1)
- DVFS governors react faster to load spikes than to load drops, which "results in a net frequency increase and power inefficiency" for frame-limited workloads (patent claim) — [USPTO 11409341](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11409341)
- Frame-aware DVFS research: a V-SYNC-aware governor on Pixel 8 Pro cut per-frame energy by up to 3% and FPS variation by 37%. An integrated CPU-GPU governor reported up to 18% energy-per-frame gains across 100+ games (mobile, not Ampere) — [ISQED 2025](https://isqed.org/English/Archives/2025/Technical_Sessions/109.html); [eScholarship](https://www.escholarship.org/uc/item/8mq1n6sd)

### Inferences
- The user's "2.0 GHz at 48% load" observation is exactly the inefficient case described by Arm and the patent. NVIDIA's boost algorithm doesn't downclock to fill the frame budget, so the fix is to cap the curve.
- Ranking for this use: **flat undervolted curve (best) > Afterburner/`-lgc` max-clock cap on the stock curve (good, lower V via the stock curve) > core offset (little effect) > power limit (not available on Windows laptops)**. `-lgc 210,1600` (example) needs an admin prompt and resets on reboot or driver reset. Script it at game launch and run `nvidia-smi -rgc` to reset.
- Interaction with the frame-gen app: TensorRT + fused_warp add ~3 ms per real frame at 2.0 GHz, which becomes ~3.75 ms at 1.6 GHz (linear scaling assumption, needs measuring). The frame budget at 60 real fps is 16.7 ms, so check the generation deadline still holds with the frame pacing.

### Gaps
- No measured Ampere-laptop power curve vs clock at a fixed fps cap was found. The user can measure it directly by sweeping `-lgc` max in 100 MHz steps at a 60 cap and logging W.
- Not confirmed whether `-lgc` is accepted by the current GeForce laptop driver on GA107 under Windows 11 (sources say "Maxwell+ GeForce" but also "not all GPUs").

---

## 3. Frame-cap methods and NVIDIA laptop power features

### Takeaway
A frame cap is the single biggest lever (one laptop test: ~55 W vs ~95 W CPU+GPU), but the user already caps at 60. Between limiters (in-game, NVCP Max Frame Rate, RTSS), power differences come mostly from how evenly they pace, and I found no measured power comparison between them. Whisper Mode and Battery Boost are opaque, older-era frame or power governors and are not useful here.

### Cited Findings
- Igor'sLab (Oct 2020, XMG PRO 17, i7-10875H): 3DMark Night Raid with an RTSS cap at 141 fps drew **~55 W CPU package + GPU vs ~95 W uncapped** (uncapped fps 210-400). No temperature numbers. Whisper Mode was described as on/off only, needing a GeForce Experience login, and possibly adding input lag — [Igor'sLab: frame limiter to de-noise gaming laptops](https://www.igorslab.de/en/using-a-frame-limiter-might-de-noise-your-gaming-laptop-without-losing-performance-and-its-now-easier-to-do-than-ever-before/)
- NVIDIA describes Whisper Mode 2.0 as a feature where you "select desired target acoustic and minimum framerate levels and the system will intelligently manage CPU and GPU power." It works plugged in only. Battery Boost 2.0 is for battery play and caps fps from 30-60 in 5 fps steps — [PC Gamer: Nvidia Max-Q laptop features](https://pcgamer.com/nvidia-max-q-laptop-features)
- Battery Boost 2.0 is listed for laptops with 4th-gen Max-Q technologies — [PC Gamer](https://pcgamer.com/nvidia-max-q-laptop-features)
- ASUS ROG recommends disabling Battery Boost and setting NVCP Manage 3D settings → Max Frame Rate instead — [ASUS ROG guide](https://rog.asus.com/us/articles/guides/how-to-improve-your-gaming-laptops-performance-on-battery-power/)

### Inferences
- For this pipeline, the cap that matters is on the **game's real frames (60)**. The overlay then presents 120. A cap that paces evenly (in-game limiter or RTSS) gives the frame-gen app evenly spaced inputs, which also matters for the interpolation timing.
- Dynamic Boost 2.0 moves power budget from CPU to GPU. At a fixed fps it doesn't add heat by itself; it only raises the ceiling. The 83 W peaks are within the 95 W TGP plus Dynamic Boost envelope.
- G-SYNC/VRR: the internal panel is driven by the iGPU in Hybrid mode, and the source search found no confirmation that G-SYNC is available on this panel. This is a gap. With VRR off, V-Sync at 144 Hz with a 60 cap gives uneven pacing, so leave V-Sync off and use the overlay app's own pacing.
- NVIDIA "Low Latency Mode = Ultra" auto-caps fps only with G-SYNC + V-Sync (from general knowledge, not sourced here), so it's irrelevant for power.

### Gaps
- No measured W or C comparison found between in-game cap, NVCP Max Frame Rate, RTSS and V-Sync on any laptop.
- No 2026 information on whether Whisper Mode still exists in the NVIDIA app for this laptop.
- G-SYNC support on the LOQ 15IAX9 internal 144 Hz panel is unconfirmed.

---

## 4. Lenovo LOQ specifics: Vantage modes, fan control, Hybrid/dGPU mode, repaste, stands

### Takeaway
Vantage offers Quiet/Balanced/Performance plus (on some LOQs) Custom and a GPU OC toggle (+100/+200 default). LOQ auto fans top out around 3500 RPM, and manual can reach 4800 RPM on the LOQ 15i Gen 9. Turning on max fan or Custom-mode fan settings while in Performance mode is a no-fps-cost way to drop temps. No hard data shows dGPU-only mode lowers GPU temperature, and vendor claims say it adds heat. PTM7950 repaste results on Lenovo laptops are anecdotal and range from a few degrees to large drops.

### Cited Findings
- LOQ 15i Gen 9 review: max automatic fan speed **3500 RPM**, raisable to **4800 RPM** in manual mode — [LaptopMedia LOQ 15i Gen 9 review p7](https://laptopmedia.com/review/lenovo-loq-15i-gen-9-review/p7/)
- Vantage Custom mode can change CPU/GPU power and thermal limits. On a Legion Slim 5i, GPU custom options reset if CPU long-term PL ≥ 105 W, and one reviewer found custom GPU TGP equal to Performance mode — [LaptopMedia Legion Slim 5i Gen 8 review p9](https://laptopmedia.com/review/lenovo-legion-slim-5i-gen-8-16-intel-2023-review-compact-gaming-device-with-powerful-hardware/p9/)
- Custom mode on the LOQ 15IAX9E under Linux "does not work" (Invalid argument). This is Linux-only and doesn't apply to Windows Vantage — [ArchWiki Lenovo LOQ 15IAX9E](https://wiki.archlinux.org/title/Lenovo_LOQ_15IAX9E)
- A Turkish forum thread asks about Vantage Custom ("özel kip") settings specifically on the LOQ 15IAX9, which suggests the mode exists on this model — [Techolay forum](https://techolay.net/sosyal/konu/lenovo-loq-15iax9-lenovo-vantage-ozel-kip-ayari-nasil-olmali.119607/?amp=1)
- Hybrid vs dGPU: HP says discrete/direct mode brings "higher power consumption, increased heat generation, and louder fan noise" (vendor claim, unmeasured). A forum user says that at 60 fps, Optimus performance is within 0-2% of direct dGPU. A Legion Slim 7 user measured FurMark 80 fps hybrid vs 70 fps dGPU — [HP OMEN guide](https://www.hp.com/au-en/shop/tech-takes/post/hp-omen-graphics-settings-hybrid-discrete-mode); [ComputerBase forum](https://www.computerbase.de/forum/threads/legion-slim-7-hybridmodus-mit-mehr-performance-als-dgpu.2182352/); [Evetech](https://evezone.evetech.co.za/quick-bytes/hybrid-mode-discrete-gpu-mode-gaming-laptops)
- PTM7950 on a LOQ 15IRH8 (RTX 4050): the user said the laptop was "constantly thermal throttling even when idle" before, and results were qualitative only — [r/GamingLaptops](https://reddit.birdcat.cafe/r/GamingLaptops/comments/1k1a4j9/before_and_after_applying_honeywell_ptm_7950)
- PTM7950 on Legion laptops: one user ran 65-81 C GPU after the swap with no baseline given. Another: "doesn't throttle. Reached 85°C max." A third claims MX5 paste ran ~5 C better than PTM7950 on the GPU, so the results conflict — [r/LenovoLegion thread](https://lr.eu.psf.lt/r/LenovoLegion/comments/rn3xhg/back_to_stock_tim_honeywell_tpm_7950)
- Other repastes: GPU -2 C / hotspot -5 C (TechPowerUp user), and an Acer Nitro 5 went from spikes to ~99 C down to 79-85 C after repaste — [TechPowerUp](https://techpowerup.com/forums/goto/post?id=5234363); [Lowyat forum](https://forum.lowyat.net/topic/5387674/+40)
- Lenovo reportedly ships some models with a PTM7958-SP paste variant (unverified forum claim) — [Lowyat forum](https://forum.lowyat.net/topic/5387674/+40)

### Inferences
- The user sees ~80 C at a 60 cap without frame gen and 87 C with it. Since 87 C is the throttle point, a 5-10 C reduction from any one method removes throttling.
- Hybrid mode off (MUX to dGPU) removes the copy of frames over PCIe to the iGPU. For **this app** it may also change the capture/overlay path, because WGC capture and the overlay would then run on the dGPU display. It's not a thermal lever, and the evidence suggests it slightly raises dGPU heat. It needs its own test with the app (it requires a reboot).
- Repaste with PTM7950 opens the laptop, and Lenovo warranty terms vary by region, so flag it as a warranty risk. The evidence is anecdotal and mixed, so rank it below the software methods.
- Stands and cooling pads: no measured LOQ deltas were found. Raising the rear to improve intake is the low-risk, no-cost option.

### Gaps
- No Notebookcheck English review of the LOQ 15IAX9 (RTX 3050) with stress-test temps was found. Notebookcheck lists only external reviews (LaptopMedia, Jarrod'sTech video Dec 2024) — [Notebookcheck LOQ 15IAX9I RTX 3050](https://www.notebookcheck.net/Lenovo-LOQ-15IAX9I-RTX-3050.913013.0.html)
- No measured cooling-pad or stand deltas for any LOQ.
- No measured dGPU-mode vs Hybrid GPU temperature or power at a fixed fps cap on any LOQ or Legion.
- It's unconfirmed whether Vantage on the 83GS exposes a fan-curve editor or only a max-fan toggle.

---

## 5. Render-side savings that keep fps (DLSS/FSR/XeSS, settings)

### Takeaway
Upscaling with the same fps cap is a large, measured power cut: Igor'sLab measured ~30% GPU power saving (2080 Ti) and ~20% (RTX 3070) when the DLSS run was capped to the native fps. At 1080p the internal resolution for DLSS Quality is 720p, so image quality cost is visible but moderate. Uncapped, DLSS converts savings to fps rather than watts.

### Cited Findings
- Igor'sLab, RTX 2080 Ti, DLSS 2.0 capped to the native-run fps: about **-80 W CPU+GPU (~24%)**, GPU alone **~-81 W (~30%)**. Without a limiter, GPU power stayed about the same — [Igor'sLab: DLSS 2.0 on the eco trip](https://www.igorslab.de/en/withnvidia-andlss-2-0-on-the-eco-trip-energy-saving-against-the-trend/2/)
- Igor'sLab, RTX 3070: limiting the DLSS run to native fps cut power "by almost 20%" — [Igor'sLab RTX 3070 FE review](https://igorslab.de/en/nvidia-geforce-rtx-3070-founders-edition-in-test-ampere-can-also-economic-and-cuddly-small/11)
- DLSS 3 frame generation on RTX 4090 (uncapped): -10% average power with +64% performance — [Digital Trends](https://www.digitaltrends.com/?p=3186584)
- Counterpoint for newer tech: Club386 (Sept 2026) reported DLSS 5 cut fps up to 48% and raised power up to 50% on RTX 5090. It doesn't apply to an RTX 3050 — [Club386](https://www.club386.com/?p=155599)

### Inferences
- For CoD on this 3050 at 1080p with a 60 cap, DLSS Quality (or FSR/XeSS if preferred) should drop GPU load notably. Scaling the desktop 20-30% to the user's 53-83 W gives roughly 10-25 W saved, but that's an extrapolation that must be measured.
- Caution for the frame-gen model: upscaled frames have different texture/edge statistics (sharpening, reconstruction). The flow net was fine-tuned on game frames (`ckpt_game/best.pt`), so verify PSNR on real CoD clips with DLSS on, per the project's verification rule.
- Settings with typically large GPU cost (shadows, volumetrics, ray tracing, high-res textures beyond VRAM) aren't sourced here.

### Gaps
- No laptop-specific (RTX 3050 or any mobile) DLSS power-at-fixed-fps measurement was found.
- No CoD-specific settings power-cost data was found.
- No measured FSR/XeSS power savings at a fixed fps were found.

---

## 6. Does temperature itself raise power (leakage) on Ampere?

### Takeaway
Yes, qualitatively: leakage grows non-linearly with temperature, and the K20 study found power rises non-linearly with both temperature and voltage, with low-V, low-T operation giving 37-48% better efficiency. I found no watts-per-degree figure for Ampere, though, and Igor'sLab notes that on modern GPUs leakage plays a smaller role than it used to. Better cooling therefore probably cuts a few watts, but the main benefit is avoiding the 87 C throttle.

### Cited Findings
- Subthreshold leakage scales roughly as T^2·e^(-b/T), so it rises non-linearly with temperature — [arXiv 2501.14757 (Heat: Satellite's meat is GPU's poison)](https://arxiv.org/pdf/2501.14757)
- Price et al., NVIDIA K20: "GPU power consumption grows non-linearly with both temperature and supply voltage," and lowering voltage while keeping die temperature low raised power efficiency "by up to 37-48% over default settings" (xGPU workload). The abstract gives no per-degree number — [arXiv 1407.8116](https://arxiv.org/abs/1407.8116)
- Igor'sLab (Vega review): leakage "no longer play[s] a major role," and the days of saving ~40 W at the same clock by keeping temps low "should be a thing of the past" — [Igor'sLab Vega temperature/clock page](https://igorslab.de/en/vega-benchmarks-performance-power-consumption-temperatures/17)

### Inferences
- For the user: lowering voltage (section 1) attacks both dynamic power (~V^2) and leakage (rises with V and T), so it compounds. Pure cooling improvements mostly buy throttle headroom, plus a modest W reduction.
- The user can measure the leakage coefficient directly. Run a fixed clock (`-lgc X,X`) and a fixed fps load, log power while temperature climbs from cold to steady state, and fit W vs C.

### Gaps
- No Ampere-specific (GA107) watts-per-degree measurement was found. The magnitude for 8 nm Samsung Ampere is unknown from these sources.

---

## Practical apply-order on this machine (synthesis; each step measured before the next, matching the project's staged-gate style)
1. Baseline: CoD, same scene, 60 cap, frame gen on, 10 min, logging avg/max W, max C, avg fps, 1% low, throttle reasons (HWiNFO or nvidia-smi CSV). No admin needed for logging.
2. Vantage: if "GPU Overclock" is on, turn it off. Keep Performance mode and set max fan if offered. Re-measure.
3. Afterburner curve (admin install): flatten at ~1600 MHz @ ~775 mV as a starting point (between the RTX 3070 Mobile 1600@750 recipe and the TPU 1700@775 report). Step down or up by 50 MHz / 12.5 mV. Stress with real CoD plus the frame-gen app, not FurMark. Re-measure; target ≥ 5-10 C lower at equal fps and 1% lows.
4. Alternative or quick test without Afterburner: admin `nvidia-smi -lgc 300,1650`, reset with `nvidia-smi -rgc`.
5. DLSS Quality in CoD with the same cap; re-verify frame-gen PSNR on DLSS clips.
6. Physical: raise the rear of the laptop and clean the fans. Repaste only if the above isn't enough (warranty risk).
