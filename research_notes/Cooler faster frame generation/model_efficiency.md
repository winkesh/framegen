# Model-level efficiency techniques for a real-time IFNet-style VFI network on an RTX 3050 Laptop (TensorRT 10.x, FP16)

Scope: ways to cut the flow network's GPU time and energy (currently ~1.8-2.0 ms net plus ~0.9 ms warp and conversions per real frame; the width 0.75 + LeakyReLU + 4-body-conv variant is about 1.12 ms) by 30-60% at <=0.1 dB PSNR loss. Research done 2026-11-09. Most VFI architecture numbers come from 2022-2023 papers measured on desktop GPUs, so treat them as relative, not absolute.

## Q1. Which lightweight real-time VFI architectures give the best quality per FLOP/latency, and what makes them fast?

### Takeaway
No 2023-2026 architecture clearly beats a RIFE/IFNet-style network on real GPU latency per dB at this size. Models with fewer FLOPs but correlation volumes or attention (AMT-S, EMA-VFI) are slower in wall-clock time than RIFE or IFRNet-S. The speed tricks that carry over are plain 3x3 convs, no cost volume, coarse-to-fine flow at low resolution, and a cheap fused warp. A different architecture is unlikely to deliver 30-60%. Shrinking the current network (fewer or narrower blocks, distilled) is the lower-risk path.

### Cited Findings
- AMT paper, Table 1 (1280x720, RTX 3090, 1000-run average). Each row gives Vimeo90K PSNR / UCF101 PSNR / latency / params / FLOPs:
  - RIFE: 35.65 / 35.28 / 29 ms / 9.8 M / 0.20 T
  - IFRNet-S: 35.59 / 35.28 / 25 ms / 2.8 M / 0.12 T
  - IFRNet-B: 35.80 / 35.29 / 30 ms / 5.0 M / 0.21 T
  - AMT-S: 35.97 / 35.35 / 51 ms / 3.0 M / 0.12 T
  - IFRNet-L: 36.20 / 80 ms / 19.7 M
  - AMT-L: 36.35 / 116 ms / 12.9 M
  - EMA-VFI (no TTA): 36.50 / 211 ms / 66 M / 0.91 T
  - AMT-G: 36.53 / 250 ms / 30.6 M / 2.07 T

  — [AMT, CVPR 2023 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2304.09790)
- AMT-S has the same FLOPs as IFRNet-S (0.12 T) yet roughly 2x the latency (51 vs 25 ms). Its efficiency tricks are correlation and updates at 1/8 resolution, computing the bidirectional correlation volume once and transposing it, two-conv update blocks instead of a ConvGRU, bilinear rather than convex upsampling, and multi-field outputs from one wider final layer (116 GFLOPs for 1 flow pair, 121 for 3, 127 for 5). The authors note that the 4D correlation volume scales quadratically with resolution. — [AMT (ar5iv)](https://ar5iv.labs.arxiv.org/html/2304.09790)
- In the RIFE paper's ablations (640x480, TITAN X Pascal), 1 IFBlock gives 35.17 dB at 12 ms, 2 IFBlocks 35.46 dB at 14 ms, and 3 IFBlocks (RIFE) 35.61 dB at 16 ms. BatchNorm cost time (21 ms) and lost quality (35.49). RIFE runs at 31 ms for 720p and 68 ms for 1080p on that GPU. RIFE-Large (2x TTA plus a 2R resolution trick) reaches 36.19 dB at 80 ms. — [RIFE, arXiv 2011.06294v12](https://arxiv.org/html/2011.06294v12)
- UPR-Net base has about 1.7 M parameters and uses lightweight recurrent modules for both bidirectional flow and synthesis. That recurrence allows resolution-aware test-time adaptation (more iterations for large motion). CVPR 2023, with an IJCV 2024 journal version. — [UPR-Net (DeepAI)](https://deepai.org/publication/a-unified-pyramid-recurrent-network-for-video-frame-interpolation); [CVPR 2023 open access](https://openaccess.thecvf.com/content/CVPR2023/html/Jin_A_Unified_Pyramid_Recurrent_Network_for_Video_Frame_Interpolation_CVPR_2023_paper.html)
- EMA-VFI's ablation table reports 36.02 dB on Vimeo90K with a 27 ms runtime for an efficient variant. The search snippet gives no GPU or resolution, so these numbers are not comparable to the others. — [EMA-VFI, arXiv 2303.00440](https://arxiv.org/pdf/2303.00440)
- Practical-RIFE ships "lite" models (4.22.lite, 4.25.lite), described as the same training framework with a lower-cost model. The developers suggest 4.22.lite for anime. vs-mlrt (the TensorRT/VapourSynth port) lists rife-v4.22-lite and v4.25-lite. I found no published speed measurement comparing lite and full models; forum users call 4.22.lite the "fastest recent" but give no numbers. — [Practical-RIFE GitHub](https://github.com/hzwer/Pratical-RIFE); [SVP forum thread](https://www.svp-team.com/forum/viewtopic.php?pid=85532)
- ANVIL (arXiv, March 2026), built for mobile NPUs, replaces learned flow with H.264 codec motion vectors used as a prealignment prior. It gets 1080p INT8 in 12.8-16.7 ms on Snapdragon 8 Gen 3 HTP, but scores 33.66 dB on Vimeo90K versus 34.26 dB for RIFE in their setup, with about 2x the LPIPS. It also requires H.264 decode with exported MVs, which a game-capture pipeline does not have. — [ANVIL, arXiv 2603.26835](https://arxiv.org/html/2603.26835v2)
- RepVGG argues that a single-op body of 3x3 conv + ReLU is the fastest family on GPUs, and that depthwise convs (MobileNet, Xception) and channel shuffle raise memory access cost and lack device support. RepVGG ran 83% faster than ResNet-50 on a 1080Ti at higher accuracy. — [RepVGG, arXiv 2101.03697](https://arxiv.org/pdf/2101.03697)

### Inferences
- Our network is already the RIFE/IFNet family (no cost volume, 3x3 convs, 3 scales), which this evidence says is the most latency-efficient family on GPUs. Correlation-volume and attention models (AMT, EMA-VFI, VFIformer) buy roughly 0.3-0.9 dB on Vimeo90K at 2-8x the latency, the opposite of what we need.
- IFRNet-S suggests that a combined single encoder-decoder with about 2.8 M parameters matches RIFE quality at about 15% lower latency (25 vs 29 ms). Our flow-only design with a separate fused warp is probably cheaper again, so a full architecture swap is unlikely to pay off.
- RIFE's block ablation puts a quality price on depth: 3 to 2 blocks cost about 0.15 dB on Vimeo90K and saved 12.5% of runtime. Dropping a whole scale probably breaks the <=0.1 dB budget. Narrowing channels and cutting body convs (as with the 0.75/4-conv variant) looks safer. Any cut must be re-measured on our game clips, because this ablation is on Vimeo at full resolution, not 1/4.
- Multi-field output (AMT) is nearly free in FLOPs (+4%) and helps occlusions, but it would require changing `fused_warp.cu` to blend N candidates. It is a quality lever that could pay for a further width cut, not a speed lever by itself.

### Gaps
- I found no published latency or PSNR numbers for Practical-RIFE 4.x lite versus full on any GPU. We would have to benchmark them ourselves (vs-mlrt ships TensorRT-ready ONNX).
- I couldn't extract the EMA-VFI-small or UPR-Net-LARGE tables (the PDF fetch failed). IFRNet's own ablation (flow distillation loss) was also not retrievable.
- I found no 2024-2026 real-time VFI paper reporting batch-1 TensorRT latency on a laptop Ampere GPU. GIMM-VFI and FILM-lite were not covered in the sources I retrieved.

## Q2. Does knowledge distillation from a larger teacher help small VFI/flow students, and by how much?

### Takeaway
Yes, and it is the cheapest quality lever for a narrowed student. In RIFE's ablation, privileged distillation added 0.24 dB over no teacher and 0.09 dB over RAFT pseudo-label distillation, at zero inference cost. Distilling our width 1.0 model into the 0.75 (or narrower) student is the natural way to win back the <=0.1 dB the speed cuts lose.

### Cited Findings
- RIFE Table 4 (Vimeo90K PSNR, all at 16 ms): self-consistency (no privileged teacher) gives 35.37 dB, RAFT-KD (RAFT flow as pseudo-label) 35.52 dB, and privileged distillation (a teacher block that sees the ground-truth middle frame) 35.61 dB. Training without distillation was "sometimes divergent." A 10x distillation loss weight prevented convergence; 0.1x slightly reduced performance. — [RIFE, arXiv 2011.06294v12](https://arxiv.org/html/2011.06294v12)
- IFRNet (CVPR 2022) uses a "task-oriented optical flow distillation loss" that focuses the student on teacher flow knowledge useful for synthesis rather than matching flow everywhere. — [IFRNet paper (CVF)](https://openaccess.thecvf.com/content/CVPR2022/papers/Kong_IFRNet_Intermediate_Feature_Refine_Network_for_Efficient_Frame_Interpolation_CVPR_2022_paper.pdf)
- ST-MFNet Mini prunes a large VFI model, then trains it with a distillation loss from the pretrained teacher (two-stage compression). The PSNR numbers weren't in the retrieved snippet. — [ST-MFNet Mini, arXiv 2302.08455](https://arxiv.org/pdf/2302.08455v2.pdf)
- An IPSJ 2023 study distilled a FlowFormer teacher into a RIFE-style student using teacher flow as pseudo ground truth. It reported qualitative results only. — [IPSJ record](https://ipsj.ixsq.nii.ac.jp/records/225950/export/json)
- PMQ-VE (2025) uses progressive multi-teacher distillation to recover quality in low-bit (2-4 bit) quantized video-enhancement models, including VFI. — [PMQ-VE, arXiv 2505.12266](https://arxiv.org/html/2505.12266v2)

### Inferences
- For our setup, the strongest recipe is to keep the existing ground-truth-aware teacher (if `train.py` already has a RIFE-style privileged block) and add output-level distillation from `ckpt_game/best.pt` (width 1.0) to the student. The loss would cover both the predicted flow/mask at each scale and the warped middle frame, with the distillation weight near 1x. RIFE shows 10x fails to converge.
- Teacher outputs can be precomputed once on the game clips on idi, so distillation adds little training cost on the 5060 Ti.
- Expected gain: the RIFE numbers suggest 0.1-0.25 dB recoverable. That is roughly the budget a width-0.5 or 3-body-conv student might lose, but this has to be verified on our clips.

### Gaps
- I found no published table giving dB recovered by distilling a narrow IFNet from a wide IFNet (same architecture, different width) on game content. This must be measured.

## Q3. Does QAT (TensorRT INT8 with explicit Q/DQ) recover the quality PTQ loses for flow regression? Which layers should stay FP16?

### Takeaway
The evidence says INT8 failures in IFNet/RIFE-style models come mainly from quantizing the flow-accumulation Add between coarse-to-fine blocks, not the convs. That matches our PTQ result (-12.6 dB on single frames). QAT with ModelOpt explicit Q/DQ, keeping flow accumulation, flow/mask heads, and warps in FP16, is the plausible way to make INT8 work. No paper reports QAT results for RIFE/IFNet, and the INT8 speed win on a batch-1 network this small is unproven. Treat it as a medium-payoff, high-effort experiment.

### Cited Findings
- ANVIL (2026) reports INT8 W8A8 (ONNX Runtime) on Xiph 1080p. RIFE (flow-up) went 26.79 to 25.90 dB (-0.89). IFRNet (flow-up) lost -0.40 dB and IFRNet (frame output) lost -4.38 dB. RIFE at 360p lost -2.03 dB (ORT) and -1.43 dB (QNN), and RIFE 480p frame-up lost up to -5.12 dB. — [ANVIL, arXiv 2603.26835](https://arxiv.org/html/2603.26835v2)
- ANVIL's per-operator sensitivity tests found that quantizing Conv alone causes small error and PReLU has no effect, while quantizing Add causes the collapse. They attribute this to the Add implementing iterative flow accumulation across stages, so errors compound. Trained RIFE flows span about ±19 px and IFRNet about ±11 px. They list QAT or keeping recurrent states in FP16 as mitigations but did not test them. — [ANVIL](https://arxiv.org/html/2603.26835v2)
- RAFT with INT8 PTQ (TensorRT, Jetson AGX Xavier) "lost all accuracy" while FP16 was fine. The authors suspect the value range is too wide for 8 bits and say QAT plus architectural changes would be needed, with some blocks kept in FP16. — [arXiv 2208.02808](https://arxiv.org/pdf/2208.02808)
- TensorRT 10.x has deprecated implicit (calibration-based) INT8. INT8 now uses explicit QuantizeLinear/DequantizeLinear nodes in the ONNX. This comes from a secondary arXiv source. — [arXiv 2608.11770](https://arxiv.org/pdf/2608.11770); [TensorRT Explicit Quantization docs](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/quantized-types-explicit-quantization.html)
- On Q/DQ placement for residual blocks, quantizing all Add inputs blocks TensorRT's Conv + ElementWise(Add) fusion. Quantize only the residual (skip) branch. ModelOpt fixed a bug that put Q/DQ on all Add inputs; its ONNX path now quantizes only the shorter skip path. — [TensorRT quantization toolkit: custom QDQ cases](https://docs.nvidia.com/deeplearning/tensorrt/tensorflow-quantization-toolkit/docs/docs/add_custom_qdq_cases.html); [ModelOpt PR #425](https://github.com/NVIDIA/TensorRT-Model-Optimizer/pull/425)
- TensorRT propagates Q nodes backward and DQ nodes forward to maximize the INT8 region. It expects a Q/DQ pair on each input of a quantizable layer. — [TensorRT Explicit Quantization docs](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/quantized-types-explicit-quantization.html)
- A practitioner report found that missing Q/DQ at non-conv boundaries (before pooling or Sigmoid) caused FP16 fallback and reformat layers. This is not official guidance. — [NVIDIA forum](https://forums.developer.nvidia.com/t/how-exactly-are-you-supposed-to-do-explicit-quantization/325824)
- NVIDIA describes QAT as inserting fake-quant ops during training so the network adapts to rounding error, and says it generally beats PTQ on accuracy. — [NVIDIA blog: FP32 accuracy for INT8 with QAT](https://developer.nvidia.com/zh-cn/blog/chieving-fp32-accuracy-for-int8-inference-using-quantization-aware-training-with-tensorrt)
- INT8 tensor-core alignment in TensorRT is 32 channels, versus 8 for FP16 dense and 16 for FP16 sparse. — [TensorRT Optimizing Performance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)
- PMQ-VE (2025) uses frame-specific clipping bounds and multi-teacher distillation for low-bit VFI and VSR. It targets 2-4 bit, not INT8 on GPUs. — [PMQ-VE](https://arxiv.org/html/2505.12266v2)

### Inferences
- Layers to keep FP16 in our IFNet: (a) the `flow = flow + delta_flow` and `mask = mask + delta_mask` accumulations between blocks, (b) the last ConvTranspose/head of each block that emits flow and mask, (c) the backward warps (grid_sample) feeding blocks 2 and 3, (d) the network input and output tensors. Quantize only the body 3x3 convs and the stride-2 down convs, which hold nearly all the FLOPs.
- Channel counts: width 1.0 (192/128/96) is INT8-aligned (multiples of 32). Width 0.75 (144/96/72) is not: 144 and 72 are not multiples of 32, so TensorRT would pad or pick slower tactics. A QAT student should use multiples of 32 (for example 160/96/64 or 128/96/64).
- Speed expectation: at batch 1 with 272x480 input, the body convs run on small feature maps (about 17x30 in block 0, 34x60 in block 1 and 68x120 in block 2, after each block's downscale and two stride-2 convs) and may be latency or launch bound rather than math bound. INT8 might give well under 2x on the convs, and Q/DQ boundaries at the FP16 islands add reformat kernels. Measure with a quick ModelOpt PTQ-with-FP16-islands build first (an hour of work) to get the speed ceiling before investing in QAT.
- Our earlier PTQ trial (entropy calibration, implicit INT8) quantized everything, including the flow Adds. ANVIL's finding suggests the -12.6 dB outlier frames came mostly from that, so an explicit-Q/DQ PTQ with FP16 islands may already land much closer, before any QAT. Judge on every frame of the real clips, not the mean.

### Gaps
- I found no published QAT result for RIFE, IFNet, IFRNet, or RAFT on TensorRT, and no measured INT8-vs-FP16 latency for a small IFNet on Ampere at batch 1.
- I did not find ModelOpt's recommended QAT hyperparameters (learning rate, epochs) for regression models. The general guidance (short fine-tune at about 1-10% of the original LR) is folklore I could not source here.

## Q4. Ampere 2:4 sparsity, RepVGG reparameterization, channel pruning, depthwise convs, and tensor-core channel alignment: what actually speeds up a small convnet in TensorRT?

### Takeaway
2:4 sparsity gives modest gains (about 20% end-to-end even on A100 at large batch, 1.5-1.8x on favorable conv layers) and TensorRT often falls back to dense tactics on small batch-1 layers, so expect 0-15% here. It is cheap to try once a sparse fine-tune exists. Depthwise or inverted-residual designs are a bad fit for GPU tensor cores. Plain 3x3 conv + (Leaky)ReLU, RepVGG-style training branches that fold away, and channel counts aligned to 8/16/32 are the GPU-friendly choices. Channel pruning (width reduction) is the main lever, and our 0.75 experiment is already pursuing it.

### Cited Findings
- 2:4 sparsity with TensorRT 8.0 on A100 FP16 gave up to about 20% higher end-to-end performance on ResNeXt-101_32x8d at large batch, and up to 36% better performance per watt at small batch. Accuracy was unchanged after the sparse-retrain recipe (for example ResNet-50 76.1 to 76.2 top-1). — [NVIDIA blog: Sparsity with Ampere and TensorRT](https://developer.nvidia.com/blog/accelerating-inference-with-sparsity-using-ampere-and-tensorrt/)
- NVIDIA's GTC 2020 talk reported per-layer convolution speedups of about 1.5-1.8x with 2:4 sparse weights on specific shapes. Sparse tensor cores double peak math (FP16 312 to 624 TOPS on A100). — [GTC 2020 S22085 slides](https://developer.download.nvidia.com/video/gputechconf/gtc/2020/presentations/s22085-accelerating-sparsity-in-the-nvidia-ampere-architecture%E2%80%8B.pdf)
- TensorRT docs say sparse tactics can be slower than dense, in which case TensorRT picks dense. Sparsity requires the kSPARSE_WEIGHTS builder flag and FP16 or INT8 conv/matmul. — [TensorRT data formats docs, via search summary](https://docs.nvidia.com/deeplearning/tensorrt/11.4.1/inference-library/data-formats-tensors.html)
- TensorRT tensor-core alignment on the conv/deconv I/O channel dimension is 8 for FP16 dense, 16 for FP16 sparse, 32 for INT8, and 4 for TF32. TensorRT warns: "Padding can increase computation and memory traffic, so compare the profile against an explicitly aligned model." Tactic choice is by measured timing, so verify tensor-core use with Nsight Systems. — [TensorRT Optimizing Performance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)
- RepVGG trains with 3x3 + 1x1 + identity branches and folds them into one 3x3 conv at inference, so the inference body is only 3x3 conv + ReLU. On a 1080Ti it ran 83% faster than ResNet-50 at higher accuracy. The authors argue depthwise conv and channel shuffle increase memory access cost and lack device support. — [RepVGG](https://arxiv.org/pdf/2101.03697)
- In RIFE, BatchNorm made the network slower (21 vs 16 ms) and worse (35.49 vs 35.61 dB). — [RIFE](https://arxiv.org/html/2011.06294v12)

### Inferences
- 2:4 sparsity: our body convs at width 0.75 are 72-144 channels on feature maps of about 17x30 to 68x120. These are small GEMMs where a batch-1 FP16 engine is probably partly memory or launch bound, so the 2x math peak won't show. Realistic: 0-15% on the network, needing a sparse fine-tune (prune with ModelOpt/ASP, then retrain about 10-20% of epochs) and channels that are multiples of 16 (72 is not). Low priority, but cheap to test with `trtexec --sparsity=force` on the existing ONNX for a speed-only upper bound before retraining.
- RepVGG reparameterization is a quality lever at zero inference cost: train each body conv as 3x3 + 1x1 + identity, then fold to one 3x3 for export. It could buy back some of the dB lost by removing body convs or narrowing (RepVGG-type gains are typically a few tenths of a point in classification; unverified for VFI). It fits our "minimal code" rule as a small module with a `fuse()` method.
- Avoid depthwise-separable or inverted-residual rewrites. On Ampere tensor cores and in TensorRT, they cut FLOPs but usually not latency, and they add kernels.
- Choose student widths with alignment in mind. For FP16 only, multiples of 8 suffice (0.75 = 144/96/72 is fine). If INT8 or sparsity are on the roadmap, pick multiples of 32 (for example 128/96/64, about 0.67 width) so one trained student serves all three paths.
- Check the network's input-channel counts. RIFE-style blocks concatenate images, warped images, mask and flow into odd channel counts (for example 7, 13 or 17), which are not multiples of 8. Zero-padding the concat to 8 or 16 channels in the model (one extra constant tensor) can let the first conv of each block use tensor-core tactics. Check in a TensorRT layer dump (`--dumpLayerInfo`) whether those convs currently run as non-tensor-core kernels.

### Gaps
- I found no measured 2:4-sparsity latency for small batch-1 convnets on laptop Ampere (sm86). The NVIDIA numbers are A100 and older TensorRT.
- I found no channel-pruning study specific to IFNet/RIFE.

## Q5. Temporal reuse: warm-starting flow, running only the finest block on some frames, skipping static frames, reusing flow

### Takeaway
Warm-starting flow from the previous pair is well established for iterative flow (RAFT) and can cut refinement iterations about 4x with a good prior. For a 3-scale IFNet, the analog is to forward-warp the previous pair's flow (constant-velocity assumption) and feed it as the starting flow for blocks 2 and 3, skipping block 0 on "easy" frames. That could save about 30-40% of network time on those frames, but no VFI paper measures it, and warm-start is known to fail on fast or non-rigid motion and at scene cuts. Skipping the network on static frames (a cheap frame diff) is a near-free, safe win for menus, cutscene pauses and idle scenes.

### Cited Findings
- RAFT popularized warm start (initialize the current flow from the previous estimate). E-RAFT notes that the previous flow must be forward-warped by itself to the new time, since copying it ignores that pixels moved. E-RAFT also adds warm start during training at no parameter cost, and it can be fine-tuned into an existing network. — [E-RAFT, arXiv 2108.10552](https://arxiv.org/pdf/2108.10552)
- With a motion-vector prior from the AV1 codec, RAFT reached EPE 2.07 px in 5 iterations, versus 20 iterations from a zero init. — [AV1 MV fidelity for optical flow, arXiv 2510.17427](https://arxiv.org/pdf/2510.17427)
- Warm start isn't always a win. SSTM reports that wide temporal gaps, fast motion and non-rigid changes (Sintel) make the initialization erroneous. M-FUSE notes that warm start gave no improvement on KITTI in earlier studies. — [SSTM, arXiv 2304.14418](https://arxiv.org/pdf/2304.14418); [M-FUSE, arXiv 2207.05704](https://arxiv.org/pdf/2207.05704)
- MVFlow uses compressed-video motion vectors as a prior for learned optical flow. — [MVFlow, arXiv 2308.01568](https://arxiv.org/pdf/2308.01568)
- ANVIL replaces learned flow with codec MVs for prealignment but loses about 0.6 dB on Vimeo90K versus RIFE. A crude prior alone is not enough, so a learned refinement must stay. — [ANVIL](https://arxiv.org/html/2603.26835v2)
- In RIFE's ablation, removing blocks (3 to 2 to 1) costs 0.15 and then 0.29 dB more when the blocks start from zero flow. That bounds what a warm start must make up for when skipping block 0. — [RIFE](https://arxiv.org/html/2011.06294v12)

### Inferences
- Block 0 (scale 4, coarsest) captures large motion. With a forward-warped previous flow (F_{t-1->t} propagated to time t, then scaled to bidirectional half-step flows), blocks 1-2 may only need to refine. Proposed experiment: train a variant whose block 1 also accepts an optional "prior flow" input (zeros when absent, as E-RAFT does), with the prior simulated in training from the previous triplet. At runtime, skip block 0 when the previous frame was not a cut and the previous flow magnitude or warp error is below a threshold.
  - Expected saving: block 0 runs at the smallest spatial size, so with widths 192/128/96 it may be less than a third of network time. Profile per block with `--dumpProfile` before building this. If block 0 is about 20-30% of the net, the saving is about 0.25-0.4 ms per frame.
  - Risk: game camera whips and HUD wobble. Fall back to full inference when warp error spikes, reusing the `is_cut()` logic.
- Static-frame skip: if the mean absolute difference between consecutive captured frames (computed in the same kernel as the input downsample) is below a tiny epsilon, present the real frame twice and skip the network. In menus, loading screens and paused scenes this removes 100% of generation cost and helps "cooler" (energy) directly.
- Reusing flow for multiple generated frames only matters for 3x/4x modes. For 2x there is one middle frame per pair.
- "Run only the finest block on some frames" is the same idea as skipping block 0 (or 0 and 1) with a prior. It needs the network trained to accept a prior, otherwise blocks 1-2 start from zero flow and quality drops as in RIFE's 1-2 block ablation.

### Gaps
- I found no VFI paper (2022-2026) that warm-starts a coarse-to-fine IFNet/RIFE from the previous pair's flow and reports speed and PSNR. This is novel for our setup and needs our own measurement on the game clips.

## Q6. Removing remaining overheads: FP16 I/O, merging resizes, fusing warp into the network, CUDA graphs

### Takeaway
The ~0.9 ms of warp and conversions outside the network is now a large share of the total (about 45% at the 1.12 ms variant). Cutting it is as valuable as shrinking the net. The practical steps: FP16 network I/O built directly from the capture conversion kernel, one kernel that does BGRA8 to FP16 plus the 1/4 downsample for both frames, keeping warp and blend in our fused CUDA kernel (don't move grid_sample into TensorRT), and capturing the whole per-frame sequence in a CUDA graph.

### Cited Findings
- On CUDA graphs, TensorRT docs say: "For models with many small kernels, that launch overhead can exceed the actual GPU work." Graphs collapse the kernel sequence into one launch. The recipe is to call `enqueueV3()` once after any shape change, then capture `enqueueV3()` between `cudaStreamBeginCapture` and `cudaStreamEndCapture` and replay with `cudaGraphLaunch`. Graphs are specific to the input size and execution context. Avoid legacy-default-stream kernels and synchronous `cudaMemcpy` during capture. No numeric speedup is given. — [TensorRT Optimizing Performance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)
- Check layer fusion with `--profilingVerbosity=detailed --dumpLayerInfo`. Builder optimization level defaults to 3; lower levels build faster but may produce slower engines. TensorRT times each tactic for at least 4 iterations by default; raising `setAvgTimingIterations()` gives more deterministic tactic selection. — [TensorRT Optimizing Performance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)
- For plugins and I/O, supporting more formats avoids internal reformat layers. — [TensorRT Optimizing Performance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)
- On Qualcomm's HTP, convolutions were only about 5.1% of RIFE's cycles; the rest went to grid_sample, warps and reformatting. ANVIL removed grid_sample from the NPU graph for this reason. This was measured on a mobile NPU, not an NVIDIA GPU, but it shows how non-conv ops can dominate. — [ANVIL](https://arxiv.org/html/2603.26835v2)

### Inferences
- FP16 I/O: if the ONNX inputs and outputs are fp32, TensorRT inserts reformat kernels at both ends. Export with fp16 I/O (cast nodes at graph edges, or `--inputIOFormats=fp16:chw --outputIOFormats=fp16:chw` in trtexec) and have our capture-conversion `.cu` write FP16 directly. This likely saves 2 reformat kernels and halves I/O bandwidth. Check the layer dump for "Reformat" layers.
- Merge conversions: one kernel reads the captured BGRA8 frame once and writes both the full-res frame the warp needs and the 1/4-res FP16 network input (box or bilinear downsample in-register). That removes a separate resize pass and an extra full-res read.
- Upsample the flow inside `fused_warp.cu` (sample the 1/4-res flow bilinearly per pixel) instead of materializing a full-res flow tensor. If that already happens, this item is done.
- Don't fuse the full-res warp into TensorRT. A grid_sample at 1080p inside the engine would be a generic, less fused kernel. Our hand-fused warp+blend is the better design (supported by the ANVIL observation that warps dominate when left to generic runtimes).
- Fold the internal warps feeding blocks 1-2 (1/4-res backward warps) and the image pyramid resizes into the network's ONNX, so TensorRT can fuse them with adjacent pointwise ops. Avoid round trips to custom kernels between blocks.
- CUDA graph: with about 52 TensorRT kernel steps plus conversion and warp kernels, at roughly 2-5 µs CPU launch cost each, launch overhead is on the order of 0.1-0.3 ms. That is an estimate, not a measurement. It matters most when the CPU is busy running the game. Capture `[convert -> enqueueV3 -> warp]` once per resolution and replay, which also reduces CPU-side jitter in frame pacing.
- Energy: lower GPU time per frame means lower clocks are possible under a frame-rate cap. NVIDIA's sparsity post shows perf/W gains (36%) can exceed raw speed gains (20%) at small batch, so measure power (nvidia-smi or NVML) as well as ms.

### Gaps
- I found no published measurement of CUDA-graph savings for a batch-1 TensorRT engine of about 50 kernels on a laptop GPU. Measure with Nsight Systems.
- I did not retrieve the TensorRT Layer Fusion Catalog to confirm whether Conv + LeakyReLU + residual Add fuse into one kernel in TensorRT 10.16 for our shapes.

## Q7. Ranking for this exact setup (expected payoff vs effort)

### Takeaway
The highest payoff per effort is the overhead work (FP16 I/O, merged conversions, CUDA graph), then finishing the narrow-student path with distillation and RepVGG branches, then temporal skips. INT8 QAT and 2:4 sparsity are experiments with uncertain gains at this tiny batch-1 size.

### Cited Findings
- Supporting numbers are in Q1-Q6:
  - RIFE block and distillation ablations — [RIFE](https://arxiv.org/html/2011.06294v12)
  - INT8 Add sensitivity — [ANVIL](https://arxiv.org/html/2603.26835v2)
  - Sparsity about 20% end-to-end at large batch — [NVIDIA blog](https://developer.nvidia.com/blog/accelerating-inference-with-sparsity-using-ampere-and-tensorrt/)
  - Alignment table and CUDA graphs — [TensorRT Optimizing Performance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)
  - Warm-start 4x fewer iterations with a good prior — [arXiv 2510.17427](https://arxiv.org/pdf/2510.17427)

### Inferences
Ranked list. Savings are my estimates against the current ~2.9 ms in-app total and must be measured.

1. **Remove I/O and conversion overhead** (FP16 network I/O, one BGRA8 to full-res FP16 + 1/4-res kernel, flow upsampling inside the warp, no Reformat layers). Effort: low (a day). Payoff: plausibly 0.2-0.5 ms of the ~0.9 ms non-network time. Zero quality risk (bit-for-bit comparable to the fp16 path).
2. **CUDA graph of convert -> enqueueV3 -> warp.** Effort: low. Payoff: about 0.1-0.3 ms of CPU launch time plus steadier pacing when the game is CPU-heavy. Zero quality risk.
3. **Narrow student + distillation + RepVGG training branches** (finishing the 0.75 / 4-body-conv line). Distill from `ckpt_game/best.pt` (RIFE shows +0.09 to +0.24 dB from distillation). Add 1x1 + identity training branches that fold away. Use aligned widths (multiples of 8, or 32 if INT8 is planned). Effort: medium (training on idi). Payoff: the 1.12 ms variant is already about 40% below the network's ~1.9 ms; distillation and RepVGG are how it stays within 0.1 dB. A further 0.67-width (128/96/64) student may be possible.
4. **Static-frame skip** (frame diff under epsilon: no network). Effort: low. Payoff: 100% of the cost on static content, which is large for energy and heat in menus and pauses. Zero quality risk when the threshold is tight.
5. **Temporal warm start / skip block 0 on easy frames.** Effort: medium-high (retrain with a prior-flow input, add runtime gating). Payoff: maybe 20-35% of network time on most gameplay frames. It is novel and needs careful fallback on cuts and fast pans. Profile block 0's share first.
6. **INT8 via explicit Q/DQ (ModelOpt), with FP16 islands** for flow/mask accumulation Adds, heads, warps and I/O. Do a quick PTQ first, then QAT if needed. Effort: medium-high. Payoff: uncertain at batch 1 and these sizes, possibly 10-30% of network time. INT8 tensor cores need 32-aligned channels. Quality risk is high without QAT, given our -12.6 dB PTQ outliers.
7. **2:4 structured sparsity.** Effort: medium (sparse fine-tune, 16-aligned channels). Payoff: likely 0-15% at batch 1. Test the upper bound first with `trtexec --sparsity=force` on the current ONNX (speed only, quality is meaningless) before retraining.
8. **Architecture swap to AMT, EMA-VFI or other correlation or attention models.** Not recommended. They have higher latency at equal FLOPs on GPUs (AMT-S 51 ms vs IFRNet-S 25 ms at the same 0.12 TFLOPs).
9. **Depthwise or inverted-residual redesign.** Not recommended on tensor-core GPUs (more memory traffic and kernels, little latency gain).

### Gaps
- All savings in the ranked list are estimates. Exact per-block and per-kernel timing for our engine (`trtexec --dumpProfile --separateProfileRun`) is needed to turn the ranking into numbers, which matches the project's "measure, don't eyeball" rule.
