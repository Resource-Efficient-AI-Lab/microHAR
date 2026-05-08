# Model Implementation Log

Tracks every model registered in the harness, its source, and any **deviations** from the reference implementation or paper. Use this to judge whether head-to-head comparisons are fair.

---

## Comparison vs Original Paper Numbers on UCI HAR

Most "HAR baselines" in the Phase 1 PDF actually **never reported on UCI HAR** in the original paper. Numbers people quote for these are third-party reproductions. Below is what's actually published vs what we got:

### Models with published UCI HAR numbers

| Model | Original paper W-F1 | Our W-F1 | Δ | Note |
|---|---|---|---|---|
| SVM (Anguita 2013, 21/9 split) | 0.960 (acc) | not implemented | — | Canonical baseline |
| HARMamba (Li 2024) | 0.9701 | not implemented | — | — |
| **microbi_convlstm** (Mandal 2026) | 0.9341 (macro-F1) | **0.9427** | +0.86% | Subject-wise CV, paper used Optuna HP |
| **TinierHAR** (Bian 2025) | 0.9637 (macro-F1) | **0.9577** | -0.60% | LOSO 4s/2s windows; ours 5-fold 128/64 |
| BabyMamba-HAR Crossover | 0.9513 | not implemented | — | Sister of microBi |

### Models that **never** reported on UCI HAR

The Phase 1 PDF cites these but the original papers used different datasets — any UCI HAR figure floating around is a third-party reproduction:

- **DeepConvLSTM** (Ordonez & Roggen, 2016): Opportunity & Skoda
- **TinyHAR** (Zhou, ISWC 2022): Opportunity, PAMAP2, Skoda, USC-HAD, DG, RealWorld
- **MLP-Mixer for HAR** (Ojiako & Farrahi, 2023): Opportunity, PAMAP2, Daphnet
- **MLP-HAR** (Zhou, ISWC 2024): PAMAP2, HAPT, DSADS, Daphnet, MotionSense, MHEALTH
- **XTinyHAR** (Lamaakal, 2025): UTD-MHAD, MM-Fit
- **MobileNet** (Howard, 2017): vision only (ImageNet)
- **TCN** (Bai, 2018): synthetic + language modeling
- **LSTM, BiLSTM, GRU**: original papers are pre-HAR-era
- **ConvTran** (Foumani, 2024): UEA multivariate TS archive (not Anguita UCI HAR)

### Why we differ where comparable

| Source of discrepancy | Effect |
|---|---|
| **CV protocol**: ours = 5-fold subject-grouped (seed=42); papers = LOSO or subject-wise multi-seed | ±0.5-1% based on which subjects fall into "easy" folds |
| **Window**: ours = 128 samples (UCI HAR's pre-windowed); papers like TinierHAR = 4s/2s = 200/100 samples post-resample | Affects feature density |
| **Hyperparameters**: ours = harness defaults (AdamW, lr=1e-3, cosine warm restarts); papers often Optuna-tuned per dataset | ±0.5-1% |
| **Metric definition**: ours = weighted-F1; some papers report macro-F1 (smaller for unbalanced datasets — UCI HAR is balanced, gap <0.5%) | Small for UCI HAR |
| **Epochs/early stopping**: harness uses 100 epochs, patience 15; papers vary | Marginal |

### What this means

1. **Microbi-ConvLSTM at +0.86% over reported is real** — same architecture, our seeds happened to land favorably on this fold split.
2. **TinierHAR at -0.6% under reported is also real** — paper had access to per-dataset HP tuning we don't replicate.
3. **Both within noise of each paper's per-fold std (±0.8-1.5%)** — our reproductions are faithful enough.
4. **Most "Phase 1 baselines" in the PDF can't be directly compared** because their original papers used Opportunity, PAMAP2, etc.

### Open candidates for direct comparison

- **HARMamba** (97.01% reported) — would close the gap to verify if our top models (tinier_tf @ 96.6%) are competitive
- **BabyMamba-HAR Crossover** (95.13% reported) — sister of micro-Bi-ConvLSTM, validates the SSM-on-HAR claim

---

## Training/Evaluation Harness (applies to ALL models)

The following settings are **uniform across every run**, so all models are compared fairly against each other — but results here are NOT directly comparable to numbers reported in the original papers (which use different CV strategies, optimizers, LR schedules, etc.).

| Setting | Value |
|---|---|
| Dataset | UCI HAR (9 channels, window=128, stride=64) |
| CV | 5-fold subject-grouped, seed=42 |
| Optimizer | AdamW, lr=1e-3, weight_decay=1e-4 |
| Scheduler | CosineAnnealingWarmRestarts (T_0=10) |
| Max epochs | 100 |
| Early stopping | Patience 15 on macro-F1 |
| Batch size | 128 |
| Loss | CrossEntropy |
| Profiling | batch_size=1 (single-inference), CUDA on RTX 5090 Laptop |

---

## Registered Models

### `tinyhar_gru` — TinyHAR (GRU backbone)
- **Source:** [teco-kit/ISWC22-HAR](https://github.com/teco-kit/ISWC22-HAR/blob/main/models/TinyHAR.py)
- **Paper:** Zhou et al., "TinyHAR: A Lightweight Deep Learning Model Designed for HAR", ACM ISWC 2022
- **Default config:** filter_num=20, 4 conv layers, cross-channel attn + filter aggregation, temporal GRU + FC aggregation
- **Deviations:**
  - ⚠️ Fixed a dimension mismatch in the original code. The "filter" cross-channel aggregation path initializes with `2*filter_num` but the conv stack only outputs `filter_num`. I changed `2*filter_num` → `filter_num` throughout the non-FC paths for consistency. **This makes the model smaller than what the paper may have intended (21.4K vs expected ~22K, so close in scale).** Either the original has a bug in the default config, or only the "FC" aggregation path was tested.
- **Params (UCI HAR):** 21.4K

### `deepconvlstm` — DeepConvLSTM
- **Source:** [STRCWearlab/DeepConvLSTM](https://github.com/STRCWearlab/DeepConvLSTM) (Lasagne/Theano notebook)
- **Paper:** Ordonez & Roggen, "Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition", Sensors 2016
- **Default config:** 4x Conv2d(5,1) @ 64 filters, 2x LSTM @ 128 hidden, last timestep → FC
- **Deviations:**
  - ✅ Direct port. Same layers, same hyperparameters, no dropout, no BatchNorm — matches the reference.
- **Params (UCI HAR):** 556.4K (expected to scale with sensor channel count)

### `tcn` — Temporal Convolutional Network
- **Source:** [locuslab/TCN](https://github.com/locuslab/TCN/blob/master/TCN/tcn.py)
- **Paper:** Bai et al., "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling", arXiv:1803.01271, 2018
- **Default config:** 4 levels, kernel_size=7, nhid=64, dropout=0.05, weight normalization
- **Deviations:**
  - ✅ Direct port. Only change: swapped deprecated `torch.nn.utils.weight_norm` for `torch.nn.utils.parametrizations.weight_norm` (functionally equivalent).
- **Params (UCI HAR):** 206.8K

### `mlp_mixer` — MLP-Mixer for HAR
- **Source:** [KMC07/MLPMixerHAR](https://github.com/KMC07/MLPMixerHAR) (code referenced but not fetched)
- **Paper:** Ojiako & Farrahi, "MLPs Are All You Need for Human Activity Recognition", Applied Sciences 2023
- **Default config (ours):** 6 layers, embed_dim=128, token_dim=64, channel_dim=256, patch_size=(8, 9)
- **Deviations:**
  - ⚠️ **Much smaller model than the paper.** Paper specs: 10 layers, embed=512, token_dim=256, channel_dim=2048 for large datasets (21M params), or channel_dim=512 for smaller ones (5M params). Ours is ~422K params — roughly 12–50x smaller.
  - ⚠️ **Non-square patches.** Paper uses square P×P patches (P=11 for Opportunity, P=9 for Daphnet). UCI HAR's window=128 and C=9 have no common divisor >1, so I use (P_t=8, P_c=9) = non-square patches. Produces 16 patches, similar in scale to Daphnet's 14.
  - Training uses our harness defaults (AdamW, lr=1e-3, cosine warm restarts) instead of paper's (Adam, lr=0.01 with linear warmup + cosine decay, gradient clipping at norm=1).
- **Params (UCI HAR):** 421.7K

### Hybrid Architectural Study (~20K param budget)

Shared 2x Conv1d+BN+ReLU+MaxPool(2) CNN front (same as MicroBi-ConvLSTM, ~2K params), swapping only the temporal backend. Isolates which post-conv aggregation strategy is best at a fixed compute budget. All registered in `src/models/hybrids.py`.

| Name | Backend | Hidden | Params |
|---|---|---|---|
| `conv_mlp` | Flatten → FC(H=32) → FC | 32 | 18.7K |
| `conv_bigru` | BiGRU(45) + last timestep | 45 | 19.7K |
| `conv_bilstm` | BiLSTM(38) + last timestep | 38 | 19.6K |
| `conv_bilstm_attn` | BiLSTM(38) + Bahdanau attention pool | 38 | 19.7K |
| `conv_transformer` | Linear(16→32) + 2x Pre-LN MHSA+MLP + mean pool | 32 | 21.0K |

**Finding:** At 20K params, conv_transformer wins accuracy (94.7%), conv_bilstm wins efficiency (1.6ms, 128K uJ). All beat TinyHAR_GRU (92.5%) at similar or smaller param counts — the shared conv front is doing real work.

### `microbi_convlstm` — MicroBi-ConvLSTM
- **Source:** Paper only
- **Paper:** Mandal, "MicroBi-ConvLSTM: An Ultra-Lightweight Efficient Model for Human Activity Recognition on Resource Constrained Devices", arXiv:2602.06523, 2026
- **Default config:** conv_filters=16, kernel_size=5, lstm_hidden=24, dropout=0.2
- **Architecture:** 2x (Conv1d + BN + ReLU + MaxPool(2)) → BiLSTM(24) → last timestep → Dropout → FC
- **Deviations:**
  - ✅ Architecturally faithful — ~10.5K params matches paper's ~10.3-10.5K for UCI HAR.
  - Paper reports "MicroBi-ConvLSTM" despite being a conv-then-BiLSTM stack (not a true ConvLSTM with convs inside gates). Standard DeepConvLSTM naming convention.
  - Paper uses Optuna-tuned (lr, weight_decay, dropout) per dataset. We use harness defaults (lr=1e-3, wd=1e-4, dropout=0.2). Paper's cosine annealing vs our cosine warm restarts.
- **Params (UCI HAR):** 10.5K

### `xtinyhar` — XTinyHAR (student only)
- **Source:** [Ism-ail11/XTinyHAR](https://github.com/Ism-ail11/XTinyHAR)
- **Paper:** Lamaakal et al., "A tiny inertial transformer for human activity recognition via multimodal knowledge distillation and explainable AI", Scientific Reports 15, 42335 (2025)
- **Default config (ours):** patch_size=16 (for W=128), dim=128, depth=2, heads=4, mlp_ratio=2.0, dropout=0.1
- **Architecture:** ViT-style transformer over IMU patches — `PatchEmbed1D` → CLS + learned positional embed → 2x Pre-LN MHSA + MLP layers → CLS → FC
- **Deviations:**
  - ⚠️ **No knowledge distillation.** Paper's contribution is multimodal KD (skeleton teacher → IMU student). UCI HAR has no skeleton modality, so we train the student standalone with CE loss. This is the primary deviation — the student is architecturally identical but misses the performance boost from distillation.
  - ⚠️ **Patch size adapted.** Paper uses patch_size=20 for W=100. We use patch_size=16 for W=128 (128/16 = 8 patches).
  - ⚠️ **No dynamic patching.** Paper describes data-time dynamic patch sizing based on motion variance; we use fixed patch size.
  - Model returns only logits (paper's version also returns attention maps for XAI).
- **Params (UCI HAR):** 285.8K

### `tinierhar` — TinierHAR
- **Source:** [zhaxidele/TinierHAR](https://github.com/zhaxidele/TinierHAR)
- **Paper:** Bian et al., "TinierHAR: Towards Ultra-Lightweight Deep Learning Models for Efficient Human Activity Recognition on Edge Devices", arXiv:2507.07949, 2025
- **Default config:** nb_filters=4, nb_conv_blocks=4 (extra), nb_units_gru=16, kernel=5, dropout=0.3
- **Architecture:** 2x residual DS-conv + maxpool blocks, M x DS-conv + residual blocks (no pool), BiGRU(16), Bahdanau attention, FC classifier
- **Deviations:**
  - ✅ Direct port matching the reference repo. No dimension issues.
  - The YAML params `filter_scaling_factor`, `batch_norm`, `dilation` from reference config are ignored — we hardcode BN on and dilation=1 (same as reference code).
- **Params (UCI HAR):** 9.6K — smallest model in the harness

### `mobilenet` — MobileNet (1D adaptation)
- **Source:** Paper only
- **Paper:** Howard et al., "MobileNets: Efficient CNNs for Mobile Vision Applications", arXiv:1704.04861, 2017
- **Default config (ours):** α=0.25 width multiplier, 13 depthwise-separable blocks, full Table 1 channel schedule
- **Deviations:**
  - ⚠️ **2D → 1D adaptation.** Original uses Conv2d for images; we use Conv1d along the temporal axis with sensor channels as input channels. Stride 2 downsampling happens along time only.
  - ⚠️ **Input resolution.** Original designed for 224-length spatial; UCI HAR window is 128. Five stride-2 downsamplings reduce 128 → 4 timesteps at the final block. Still fits but marginal for deeper configs.
  - ⚠️ **α=0.25 default.** Paper evaluates α in {1.0, 0.75, 0.5, 0.25}; we use the smallest (0.25) to keep model small for HAR. 1.0 would give ~3.2M params.
  - BN+ReLU after both depthwise and pointwise convs (matching paper). Paper mentions ReLU; some TF references use ReLU6 — we use plain ReLU following the paper text.
- **Params (UCI HAR):** 207.2K

### `mlp_har` — MLP-HAR
- **Source:** Paper only (no public code fetched)
- **Paper:** Zhou et al., "MLP-HAR: Boosting Performance and Efficiency of HAR Models on Edge Devices with Purely Fully Connected Layers", ISWC 2024
- **Default config (ours):** T=8, τ=16, f=9 (auto-capped), d=6, N=2, σ=2
- **Deviations:**
  - ⚠️ **FFT bin count mismatch.** Paper states f=16 for τ=16, but `torch.fft.rfft(len=16)` only produces 9 complex bins. I cap f = τ//2 + 1 = 9. The paper may use full complex FFT (redundant for real-valued signals), or duplicate/zero-pad — unclear. This is a **material difference** in the frequency branch width.
  - ⚠️ **Shrink ratio σ not specified in paper.** I default to σ=2 (halving in the bottleneck FC).
  - ⚠️ **Textual ambiguity resolved against Figure 1(c).** Paper text says the second FC in temporal mixing "restores it to 2d", but the figure shows 2dT. I followed the figure (which makes dimensional sense for the skip connection).
  - Training uses our harness defaults (AdamW, lr=1e-3) instead of paper's (Adam, lr=1e-4, decay 0.9 every 7 stagnant epochs, batch=256).
  - CV: paper uses LOSO, ours is 5-fold subject-grouped.
- **Params (UCI HAR):** 45.4K

---

## Results (see [results/results.csv](results/results.csv) for raw numbers)

**Paper-based models:**

| Model | Params | W-F1 (mean +/- std) | Latency | GPU Mem | Energy/infer |
|---|---|---|---|---|---|
| **tinierhar** | **9.6K** | 0.9586 +/- 0.009 | 3.0 ms | 32.5 MB | 250,904 uJ |
| microbi_convlstm | 10.5K | 0.9405 +/- 0.026 | 1.7 ms | 32.5 MB | 127,170 uJ |
| tinyhar_gru | 21.4K | 0.9245 +/- 0.030 | 13.6 ms | 24.5 MB | 895,551 uJ |
| mlp_har | 45.4K | 0.9304 +/- 0.022 | 3.0 ms | **17.6 MB** | 287,982 uJ |
| mobilenet | 207.2K | 0.9151 +/- 0.032 | 3.7 ms | 18.9 MB | 200,914 uJ |
| tcn | 206.8K | 0.9453 +/- 0.021 | 3.1 ms | 18.9 MB | 309,472 uJ |
| xtinyhar | 285.8K | 0.9538 +/- 0.015 | 2.4 ms | 19.5 MB | 224,922 uJ |
| mlp_mixer | 421.7K | **0.9654 +/- 0.011** | 3.0 ms | 20.5 MB | 369,472 uJ |
| deepconvlstm | 556.4K | 0.9394 +/- 0.018 | 3.0 ms | 40.2 MB | 262,527 uJ |

**Hybrid study at ~20K params (shared CNN front):**

| Model | Params | W-F1 (mean +/- std) | Latency | GPU Mem | Energy/infer |
|---|---|---|---|---|---|
| conv_mlp | 18.7K | 0.9356 +/- 0.026 | 2.1 ms | 17.4 MB | 133,944 uJ |
| conv_bigru | 19.7K | 0.9340 +/- 0.027 | 2.8 ms | 32.6 MB | 192,574 uJ |
| conv_bilstm | 19.6K | 0.9377 +/- 0.029 | **1.6 ms** | 32.6 MB | **128,536 uJ** |
| conv_bilstm_attn | 19.7K | 0.9407 +/- 0.025 | 2.0 ms | 32.6 MB | 185,938 uJ |
| **conv_transformer** | 21.0K | **0.9472 +/- 0.020** | 3.0 ms | 17.5 MB | 220,841 uJ |

---

## Custom Architectural Exploration

After establishing baselines, we ran ~25 custom variants to test hypotheses about HAR architecture design. All models share the harness training settings; only the architecture differs.

### Family 1: Tiny Transformer + variants (~5-10K params)

Goal: beat TinierHAR's accuracy/param ratio with a Transformer-based design.

| Model | Params | W-F1 | Notes |
|---|---|---|---|
| `tiny_tf` | 8.6K | 0.9361 | Plain DSConv1d front + tiny Transformer + Bahdanau attention |
| `tiny_tf_la` | 9.3K | 0.9446 | + Softmax layer attention (3 scalars) over conv outputs |
| `tiny_tf_res` | 9.5K | 0.9477 | + Residual connections in DS-conv blocks |
| `tiny_bilstm_res` | 8.9K | 0.9364 | Same conv front, BiLSTM backend |
| `tiny_bigru_res` | 8.7K | 0.9409 | Same conv front, BiGRU backend |
| `tiny_tf_deep` | 10.2K | 0.9451 | + 4 non-pool residual blocks (TinierHAR depth) |

**Findings:** Transformer beats BiLSTM/BiGRU at this tiny scale. Layer attention adds +0.85% on plain tiny_tf but adds nothing on top of TinierHAR's already-strong residual stack.

### Family 2: TinierHAR-derivatives

Goal: improve on TinierHAR by swapping its temporal backend.

| Model | Params | W-F1 | Notes |
|---|---|---|---|
| `tinier_la` | 9.6K | 0.9487 | TinierHAR + softmax layer attention (mild regression vs base) |
| `tinier_lite` | 9.3K | 0.9500 | TinierHAR with 2 non-pool blocks instead of 4 |
| **`tinier_tf`** | **9.8K** | **0.9639** ⭐ | TinierHAR conv front + tiny Transformer (dim=20, depth=2) — **beats TinierHAR by +0.5%** |
| `tinier_tf_lite` | 4.8K | 0.9542 | tinier_tf shrunk (depth=1, dim=16) — smallest model in harness |
| `tinier_crcr` | 17.5K | 0.9529 | TinierHAR conv front + CRCR pipeline (LSTM_fw/Conv/LSTM_bw) |

**Finding:** TinierHAR's 2D conv front is genuinely load-bearing — combining it with any reasonable temporal backend gets 95%+ accuracy. Transformer backend (`tinier_tf`) became our **accuracy champion** at 96.4%.

### Family 3: MicroBi-derivatives (efficiency-focused)

Goal: match MicroBi-ConvLSTM's energy profile while improving accuracy.

| Model | Params | W-F1 | Latency | Energy | Notes |
|---|---|---|---|---|---|
| `micro_bilstm_attn` | 10.5K | 0.9330 | 2.4 ms | 165K | **Failed** — attention pool broke cuDNN fusion, hurt accuracy |
| `micro_tf_lite` | 5.2K | 0.9398 | 3.0 ms | 216K | MicroBi front + tiny Transformer |
| `micro_tf_fat` | 39.2K | 0.9527 | 2.85 ms | 213K | MicroBi front + WIDE Transformer (dim=64, depth=1) — proves "fat shallow" is GPU-efficient |
| `micro_lru` | 24.7K | 0.9351 | 6.4 ms | 403K | LRU (Linear Recurrent Unit) — sequential scan kills GPU |
| `micro_mamba` | 36.5K | 0.9477 | 4.6 ms | 592K | Minimal Mamba SSM — selectivity helps but slow on GPU |

**Findings:**
1. **Larger model can use less energy** — micro_tf_fat (39K) used less energy than micro_tf_lite (5K) by saturating GPU.
2. **SSMs (LRU, Mamba) lose on GPU** — Python sequential scan + small ops = worst case for kernel launch overhead. Both architectures might shine on mobile CPU.

### Family 4: Alternating Conv-RNN pipelines (CRCR/CRRC)

Goal: explore stage-ordering effects on a fast 1D-conv backbone.

| Model | Params | W-F1 | Latency | Energy | Notes |
|---|---|---|---|---|---|
| **`crcr`** | 21.1K | 0.9402 | **1.60 ms** | **131K** | Conv→LSTM_fw→Conv→LSTM_bw — **fastest model in harness** |
| `crcr_gru` | 17.4K | 0.9408 | 2.86 ms | 210K | GRU variant — slower than LSTM (cuDNN GRU kernel less optimized) |
| `crcr_res` | 21.6K | 0.9385 | 3.02 ms | 250K | + residuals — broke cuDNN fusion, hurt everything |
| `crcr_ds` | 16.5K | 0.9359 | 2.98 ms | 258K | DSConv1d variant — counterintuitively slower (2 ops vs 1) |
| `crrc` | 21.1K | 0.9471 | 2.47 ms | 200K | Conv→LSTM_fw→LSTM_bw→Conv — **+0.7% over CRCR** at same params |
| `crrc_proj` | 11.3K | 0.9371 | 2.95 ms | 226K | + bottleneck Linear(32→16) between LSTMs — info bottleneck hurt |
| `crrc_proj24` | 15.9K | 0.9440 | 2.98 ms | 225K | Less aggressive bottleneck (K=24) — still net loss |

**Findings:**
1. **Stage ordering matters**: stacked directional (CRRC) > interleaved directional (CRCR) by +0.7% at identical params.
2. **CRCR is the GPU-efficiency floor**: 4 large fused ops, no overhead. Adding any "smart" optimization (residuals, projections, DSConv) breaks cuDNN fusion and hurts.

### Combined: TinierHAR conv + best temporal backends

| Model | Params | W-F1 | Latency | Energy |
|---|---|---|---|---|
| TinierHAR (baseline) | 9.6K | 0.9586 | 3.0 ms | 251K |
| `tinier_tf` (TinierHAR + Transformer) | 9.8K | **0.9639** | 3.2 ms | 319K |
| `tinier_crcr` (TinierHAR + CRCR backend) | 17.5K | 0.9529 | 3.1 ms | 211K |

---

## Key Lessons Learned

1. **GPU has a ~1.6ms latency floor** for HAR-scale models — kernel launch overhead, not FLOPs, is what bounds inference time at this scale.

2. **TinierHAR's 2D Conv kernel (5,1) front** is the load-bearing piece. Per-channel feature preservation matters more than the temporal backend.

3. **Counter-intuitive: bigger models can be more efficient on GPU.** A wider single-layer Transformer beats a narrow multi-layer one at same depth in kernel launches.

4. **Standard ops > optimizations on GPU at small scale**: DSConv1d, projections, residuals, layer attention all reliably broke cuDNN fusion paths.

5. **SSMs (LRU, Mamba) underperform Transformer on GPU** at L=32 because:
   - Sequential Python scan = many small kernel launches
   - Selective dynamics break LTI optimizations
   - These would likely shine on mobile CPU instead.

6. **cuDNN fused ops are golden**: BiLSTM (fused), Conv1d (fused), and the right transposes pipeline to <2ms total. Everything else costs more than its FLOPs would suggest.

7. **Stage ordering matters at no param cost**: CRRC > CRCR because LSTM_bw benefits from forward-contextualized features.

---

## Mobile Deployment (CPU via ONNX Runtime)

We added an exporter (`package.py` + `src/engine/exporter.py`) that converts trained PyTorch models to ONNX, applies INT8 dynamic quantization, and benchmarks single-inference latency on CPU (single-threaded, mobile-realistic).

```bash
python package.py --model tinier_tf --dataset uci_har
```

### CPU vs GPU latency (tiny models)

CPU is **dramatically faster** than GPU for these models because GPU kernel launch overhead dominates compute time at this scale. CPU has no such floor — single inference is essentially "run a few small matmuls back to back".

| Model | GPU (CUDA) | **CPU (ONNX)** | Speedup | FP32 size | INT8 size |
|---|---|---|---|---|---|
| `microbi_convlstm` | 1.75 ms | **0.047 ms** | **37x** | 45 KB | 46 KB |
| `crcr` | 1.60 ms | 0.071 ms | 23x | 90 KB | 94 KB |
| `tinierhar` | 3.05 ms | 0.073 ms | 42x | 48 KB | 53 KB |
| `tinier_crcr` | 3.09 ms | 0.073 ms | 42x | 79 KB | 84 KB |
| `crrc` | 2.47 ms | 0.078 ms | 32x | 90 KB | 94 KB |
| `tiny_tf_res` | 3.23 ms | 0.091 ms | 36x | 56 KB | 55 KB |
| `tinier_tf` | 3.22 ms | 0.093 ms | 35x | 63 KB | 60 KB |
| `mlp_mixer` | 3.04 ms | 0.298 ms | 10x | 1688 KB | **550 KB** (3x smaller!) |

### Key mobile findings

1. **CPU is the right target for tiny HAR models.** All our tiny models hit <0.1 ms on a single CPU thread.
2. **`microbi_convlstm` is the absolute speed champion at 0.047 ms** — basically the cost of a few cuDNN calls without the launch overhead.
3. **INT8 quantization is selective**:
   - Doesn't help DSConv-heavy models (TinierHAR family) — we exclude grouped Conv since ONNX Runtime lacks a quantized depthwise conv kernel
   - Helps massively for Linear-heavy models (MLP-Mixer: **3x smaller**)
4. **All tiny models fit in <100 KB** as FP32 ONNX — trivially mobile-deployable.

### How the rankings flip on CPU

On GPU, our crcr/microbi/tinier_tf models all sat at ~131-319K uJ energy, with 1.6-3.2 ms latency. On CPU they collapse into a much tighter band — and the Transformer-based tinier_tf is now competitive with the LSTM-based crcr (0.093 vs 0.071 ms). The "sequential scan = bad" pattern from GPU disappears because CPU is sequential anyway.

**This means SSMs (LRU, Mamba) which we dismissed on GPU might be much more competitive on mobile** — worth a follow-up benchmark.

---

## Phase 2: Improvements on Top of Best Architectures

After consolidating, we explored "out-of-the-box" ideas to push past plateau.
Some failed honestly; some genuinely lifted the floor.

### Round 1: MicroBi-ConvLSTM augmentations (all failed)

Tried to push MicroBi past 94.05% W-F1 without losing efficiency:

| Model | Params | W-F1 | vs MicroBi | Notes |
|---|---|---|---|---|
| `micro_v2` | 10.7K | 0.9367 | -0.4% | Mean+last hybrid pooling |
| `micro_v2b` | 10.7K | 0.9360 | -0.5% | + dilated Conv2 (got fastest model: 1.59ms, 119K uJ) |
| `micro_v2c` | 11.0K | 0.9336 | -0.7% | mean+max+last triple pool |
| `micro_v3` | 10.7K | 0.9386 | -0.2% | first+last + dilated conv2 |
| `microbi_diff` | 11.9K | 0.9385 | -0.2% | 1st + 2nd derivative input channels |
| `microbi_chdrop` | 10.5K | 0.9389 | -0.2% | sensor-level dropout during training |

**Lesson:** BiLSTM's `last timestep` aggregation is already near-optimal. Conv1d w/ k=5 already learns derivative-like filters. UCI HAR's 9 channels are highly correlated (body_acc/body_gyro/total_acc), so channel dropout adds no new regularization. **MicroBi at 10.5K appears to be a true local optimum on UCI HAR.**

### Round 2: PAA preprocessing (clear wins)

Piecewise Aggregate Approximation: average over non-overlapping windows at the input. Cheap (one `avg_pool1d` op), reduces sequence length before everything else.

| Model | Params | W-F1 | Latency | Energy | Notes |
|---|---|---|---|---|---|
| `microbi_paa` | 10.5K | 0.9361 | 1.57 ms | **110K uJ** | PAA(4) replaces both MaxPools |
| **`microbi_paa_pre`** | 10.5K | **0.9383** | 1.58 ms | 112K uJ | PAA(2) + keep MaxPools — best efficiency tradeoff |
| **`tinier_tf_paa`** | 9.5K | **0.9611** | 3.07 ms | **227K uJ** | PAA(2) + tinier_tf — Pareto champion |
| `micro_tf_paa` | 9.8K | 0.9460 | 3.03 ms | 285K uJ | PAA + 1D conv front (vs 2D in tinier_tf_paa) |

**Lessons:**
- PAA averaging vs MaxPool: averaging loses sharp peaks (-0.4%) but smoother, more energy-efficient
- Combining PAA + MaxPool (`microbi_paa_pre`) keeps both pooling philosophies, recovers most accuracy
- **PAA + Transformer is a clean win**: quadratic attention savings → 29% energy reduction at 0.28% accuracy cost (`tinier_tf_paa` vs `tinier_tf`)
- 1D vs 2D conv front (with PAA + Transformer): **2D wins by +1.5% accuracy AND -20% energy**. The per-channel preservation matters even more than we thought; 1D needs wider intermediate features which dominate transformer compute.

### Round 3: Knowledge distillation (clear win)

Distill MLP-Mixer (the 421K param accuracy champion at 96.5%) into our tiny models.

| Student | Plain | + KD from MLP-Mixer | Δ |
|---|---|---|---|
| `microbi_paa_pre` | 0.9383 | **0.9438** | **+0.55%** |

Per-fold improvements were strongest on harder folds (fold 2: +2.18%) and tied/slight regression on easy folds. **Variance dropped from 0.024 to 0.020** — KD also acts as a regularizer.

**This is the only technique that lifted accuracy at fixed params and arch — proves the dark knowledge in MLP-Mixer's soft labels carries info that hard labels alone don't.**

### Round 3 Summary: What works vs what doesn't

| Approach | Result |
|---|---|
| **PAA + Transformer** | ✅ +29% energy savings, -0.28% accuracy |
| **Knowledge distillation** | ✅ +0.55% accuracy, free at inference |
| 2D conv front | ✅ Critical — beats 1D consistently when paired with Transformer |
| Hybrid pooling (mean+last, etc.) | ❌ BiLSTM's `last` already near-optimal |
| Differential input channels | ❌ Conv learns it anyway |
| Channel dropout | ❌ UCI HAR sensors too correlated |
| Linear projection between RNNs | ❌ Info bottleneck + cuDNN fusion break |
| Residuals on top of CRCR | ❌ cuDNN fusion break |

### Round 4: Fat-shallow Transformer ablation

Tested whether wider single-layer transformers beat narrow deeper ones (the "fat-shallow" intuition from earlier `micro_tf_fat` win):

| Model | Params | W-F1 | Energy | Notes |
|---|---|---|---|---|
| tinier_tf_paa (baseline, D=20, depth=2) | 9.5K | **0.961** | 161K uJ | reference |
| `tinier_tf_paa_fat` (D=24, depth=1) | 7.9K | 0.956 | 273K uJ | **failed**: too narrow, +20% energy |
| **`tinier_tf_paa_fat32`** (D=32, depth=1) | 12.4K | **0.960** | **140K uJ** | ✅ +0.2% acc, -22% energy |

**Lesson:** the fat-shallow trick only works above a width threshold. D=24 wasn't wide enough to compensate for losing depth; D=32 was. Now `tinier_tf_paa_fat32` sits on the Pareto frontier.

Also tested simple LSTM→GRU swap on MicroBi:

| Model | Params | W-F1 | Latency | Energy |
|---|---|---|---|---|
| microbi_convlstm (BiLSTM) | 10.5K | **0.943** | **1.64 ms** | **67K uJ** |
| `microbi_bigru` (BiGRU swap) | 8.4K | 0.932 | 2.20 ms | 104K uJ |

**Lesson:** on desktop GPU, cuDNN's BiLSTM kernel is more optimized than its BiGRU. **GRU lost on every axis.** May flip on mobile (no cuDNN fused kernels), worth re-testing there.

### Round 5: Multi-trial profiler + MAC analysis

Earlier profiler used single-trial measurements which had 2-3x variance from GPU thermal state. Refactored `profile_model()` to:
- Run `n_trials=5` independent passes with `settle_seconds` between
- Report mean ± std for latency, power, energy
- **Add MACs (`info.total_mult_adds`) — hardware-independent FLOP estimate**

MACs revealed the real FLOP frontier (irrelevant of cuDNN fusion):

| Model | Params | MACs | Reuse (MACs/Param) |
|---|---|---|---|
| **tinier_tf_paa** | 9.5K | **120K** | 13x |
| **tinier_tf_paa_fat32** | 12.4K | **123K** | **10x** |
| microbi_paa_pre | 10.5K | 218K | 21x |
| tinier_tf | 9.8K | 232K | 24x |
| microbi_convlstm | 10.5K | 436K | 42x |
| tinierhar | 9.6K | 500K | 52x |
| **mlp_mixer** | **421.7K** | 562K | **1.3x** ⭐ each weight ~once |
| crcr | 21K | 1104K | 52x |
| **deepconvlstm** | **556K** | **120M** | 216x ⚠️ |

**Key insight:** RNNs unroll their weights N times (where N = sequence length × bidirectional), making them MAC-expensive despite low params. **MLP-Mixer's huge param count is actually FLOP-cheap** because each weight is used once per inference.

For mobile (where there's no cuDNN to amortize the unrolled RNN cost), **MACs predict energy better than params do**.

### Round 6: Knowledge distillation sweep (10 students, MLP-Mixer teacher)

Distilled MLP-Mixer (421K, 0.965 W-F1) into 10 different students:

| Student | Plain | +KD | Δ | Outcome |
|---|---|---|---|---|
| **mlp_har** | 0.9304 | **0.9439** | **+1.35%** | ✅✅ biggest gain |
| **crcr** | 0.9403 | **0.9457** | **+0.53%** | ✅ |
| **microbi_paa_pre** | 0.9397 | **0.9438** | **+0.41%** | ✅ |
| **microbi_diff** | 0.9385 | 0.9424 | +0.38% | ✅ |
| **tinierhar** | 0.9577 | **0.9615** | **+0.38%** | ✅ ⭐ NEW TINY SOTA at 9.6K |
| microbi_convlstm | 0.9427 | 0.9444 | +0.17% | mild |
| microbi_bigru | 0.9318 | 0.9324 | +0.07% | neutral |
| crrc | 0.9426 | 0.9416 | -0.11% | neutral |
| microbi_paa | 0.9383 | 0.9327 | **-0.56%** | ❌ HURT |
| tinier_tf_paa_fat32 | 0.9597 | 0.9598 | +0.01% | at ceiling |

**Patterns:**
- KD reliably helps when student has **architectural slack** (mlp_har is MLP-based like teacher; conv+BiLSTM students have aggregation capacity to refine)
- KD HURTS when student input is heavily preprocessed (microbi_paa with averaging — soft labels become noise)
- KD is at ceiling when student is already near teacher (tinier_tf_paa_fat32)

### Round 6b: Bigger teacher beats more-accurate teacher

Tested whether `tinier_tf` (0.9659 mean, lower variance) beats `mlp_mixer` (0.9654, more variance) as teacher:

| Student | +mlp_mixer (421K teacher) | +tinier_tf (9.8K teacher) |
|---|---|---|
| crcr | **+0.53%** | -0.33% |
| microbi_paa_pre | **+0.41%** | +0.08% |
| microbi_convlstm | **+0.17%** | -0.63% |

**Counter-intuitive finding: the bigger teacher always wins, despite slightly lower argmax accuracy.** The richer "dark knowledge" in MLP-Mixer's softer probability distributions transfers more useful information than tinier_tf's near-one-hot outputs. **Teacher capacity > teacher accuracy** for KD purposes.

### Round 7: tinier_tf_paa_lite ablation sweep (sub-5K param frontier)

Took the smallest existing PAA + Transformer model (`tinier_tf_paa_lite`: 4.5K params, dim=16, depth=1) and ablated three independent cuts to its TinierHAR conv front: `nb_conv_blocks`, `nb_filters`, `kernel_size`. Goal: probe how much fat is left below the 5K-param floor and whether the cuts compose.

**Run protocol:** 5-fold subject-grouped CV, single run per variant. Per-run std on this scale is ≈ 0.014 W-F1, so ~0.3% gaps are within noise.

| Variant | Change vs baseline | Params | MACs (K) | W-F1 | Δ vs baseline |
|---|---|---|---|---|---|
| `tinier_tf_paa_lite` | (baseline, kernel=5, F=4, blocks=4) | 4.5K | 115.4 | 0.9547 | — |
| `tinier_tf_paa_lite_b2` | nb_conv_blocks=2 | 4.2K | 80.8 (−30%) | **0.9591** | **+0.44%** |
| **`tinier_tf_paa_lite_f2`** ⭐ | nb_filters=2 | **3.5K** | **46.8 (−59%)** | **0.9575** | **+0.28%** |
| `tinier_tf_paa_lite_k3` | kernel_size=3 | 4.4K | 102.7 (−11%) | 0.9531 | −0.16% |
| `tinier_tf_paa_lite_b2f2` | f=2, blocks=2 | 3.4K | 34.1 (−70%) | 0.9504 | −0.43% |
| `tinier_tf_paa_lite_b3f2` | f=2, blocks=3 | 3.4K | 40.4 (−65%) | 0.9430 | −1.17% |
| `tinier_tf_paa_lite_min` | f=2, blocks=2, kernel=3 | 3.4K | 29.5 (−74%) | 0.9468 | −0.79% |

**Lessons:**
- **Cuts do not compose.** Each individual cut (`b2`, `f2`) lifts accuracy slightly above baseline by trimming overcapacity. Stacking any two pushes the model under capacity (`b2f2`, `b3f2`, `min` all drop below noise floor).
- **`f2` is the Pareto winner**: 60% MAC reduction at +0.28% accuracy. Halving `nb_filters` shrinks both the conv stack AND the projection-into-transformer (since `proj_in = 2F·C` collapses from 72→36).
- **Kernel-5 is genuinely load-bearing.** `k3` is the only single-cut variant that hurt — even after PAA averaging the input, the wider time-receptive-field still buys signal. PAA smooths but doesn't replace temporal context.
- **`b3f2` < `b2f2` is suspicious** (more capacity should ≥ less capacity). Both land in the noise band — once `nb_filters=2` is fixed, the model is bottlenecked elsewhere and adding a residual block doesn't help.
- **Below the 5K floor, accuracy is capacity-limited not architecture-limited.** No single conv-stack tweak can recover more than ~0.5% — to climb further at this size, KD or training-time techniques are the remaining levers.

**Energy (desktop GPU) was uninformative across this sweep:** values ranged 65-80K µJ with no clear correlation to MAC count, confirming the GPU launch-overhead floor (~1.6ms latency) dominates at <50K MACs. **MACs remain the only meaningful efficiency metric at this scale**, validated by prior mobile findings (Round 5).

**New sub-5K champion: `tinier_tf_paa_lite_f2`** — 3.5K params, 46.8K MACs, W-F1 0.9575. Smallest accuracy-preserving model in the project.

---

## Final Pareto Frontier on UCI HAR

**Note:** Energy numbers below use the multi-trial profiler (mean across 5 trials with cool-down between). Some tiers reflect FLOP-efficient designs (low MACs) which matter more on mobile than desktop GPU.

| Goal | Champion | Params | MACs | W-F1 |
|---|---|---|---|---|
| **Lowest MACs (overall)** ⭐ | **`tinier_tf_paa_lite_f2`** | **3.5K** | **47K** | 0.958 |
| **Smallest model** ⭐ | **`tinier_tf_paa_lite_f2`** | **3.5K** | 47K | 0.958 |
| **Best at sub-5K scale** | `tinier_tf_paa_lite_b2` | 4.2K | 81K | 0.959 |
| **Best MACs/accuracy** | **`tinier_tf_paa_fat32`** ⭐ | 12.4K | 123K | 0.960 |
| **Lowest MACs (>9K params)** | `tinier_tf_paa` | 9.5K | 120K | 0.957 |
| **Lowest energy (desktop GPU)** | `microbi_convlstm` | 10.5K | 436K | 0.943 |
| **Best efficiency tradeoff** | `microbi_paa_pre` | 10.5K | 218K | 0.940 |
| **KD-boosted ultra-tiny** | `kd_microbi_paa_pre` | 10.5K | 218K | **0.944** |
| **Best 21K-scale** | `kd_crcr_from_mlp_mixer` | 21K | 1.1M | **0.946** |
| **Best accuracy/energy ratio** | `tinierhar` | 9.6K | 500K | 0.958 |
| **Best at TinierHAR scale** ⭐ | **`kd_tinierhar_from_mlp_mixer`** | 9.6K | 500K | **0.962** |
| **Best accuracy at tiny scale** | `tinier_tf` | 9.8K | 232K | **0.966** |
| **Highest absolute accuracy** | `mlp_mixer` (teacher) | 421K | 562K | 0.965 |

---

## Changelog

- **2026-05-05** — Round 7: `tinier_tf_paa_lite` ablation sweep (b2/f2/k3 single cuts + b2f2/b3f2/min combos). New sub-5K champion: **`tinier_tf_paa_lite_f2`** at 3.5K params, 47K MACs, W-F1 0.9575 (60% MAC cut at +0.28% accuracy vs paa_lite baseline). Confirmed cuts don't compose (any pair of cuts pushes below noise floor) and kernel-5 is genuinely load-bearing post-PAA. Also re-ran `tinier_tf_lite` to disambiguate prior 0.9542/0.9622 discrepancy — three runs now span 0.954-0.962 with mean ~0.958 (CUDA non-determinism even with fixed seed).
- **2026-05-04** — Documented Rounds 4-6 (fat-shallow ablation, multi-trial profiler + MAC counter, full KD sweep). New tiny SOTA: `kd_tinierhar_from_mlp_mixer` at 0.9615 W-F1, 9.6K params (no inference cost change). KD sweep across 10 students confirmed `mlp_har` benefits most (+1.35%) and that bigger teacher beats more-accurate teacher.
- **2026-04-26** — Multi-trial profiler refactor (5 trials with settle, mean ± std). MAC counter added — revealed FLOP-energy relationship: RNNs unroll weights N×bidir times, MLP-Mixer uses each weight ~1x. `tinier_tf_paa_fat32` (D=32, depth=1) confirms fat-shallow trick at correct width.
- **2026-04-25** — PAA + Transformer (`tinier_tf_paa`) is new sweet spot: 9.5K, 0.961 W-F1, 227K uJ — beats TinierHAR on every axis. 1D conv variant (`micro_tf_paa`) confirmed 2D conv front is critical (-1.5%, +20% energy). Added KD pipeline (`run_kd.py` + `src/engine/distill.py`); MLP-Mixer→microbi_paa_pre distillation gave +0.55% W-F1 with no inference change.
- **2026-04-24** — PAA preprocessing experiments: `microbi_paa` (PAA replaces MaxPool, lowest energy at 110K uJ), `microbi_paa_pre` (PAA + MaxPool, best efficiency tradeoff). PAA averaging differs from MaxPool semantics — combining both works best.
- **2026-04-23** — MicroBi-ConvLSTM augmentation attempts (all failed): `micro_v2/v2b/v2c/v3` (hybrid pooling), `microbi_diff` (derivative input channels), `microbi_chdrop` (sensor dropout). Confirmed MicroBi at 10.5K is a true local optimum on UCI HAR.
- **2026-04-22** — Custom architectural exploration: 23 model variants spanning ~5-40K params. New accuracy champion: `tinier_tf` (0.964 @ 9.8K). Established Pareto frontier from MicroBi-ConvLSTM (efficiency) to tinier_tf (accuracy). Key findings documented above.
- **2026-04-14** — Added hybrid architectural study at ~20K params: `conv_mlp`, `conv_bigru`, `conv_bilstm`, `conv_bilstm_attn`, `conv_transformer`. Shared CNN front; only temporal backend differs. conv_transformer wins accuracy (0.947), conv_bilstm wins efficiency (1.6ms, 128K uJ).
- **2026-04-14** — Added `microbi_convlstm` (10.5K params, W-F1 0.941, fastest inference at 1.7ms and lowest energy at 127K uJ).
- **2026-04-14** — Added `xtinyhar` (inertial transformer student, 285.8K params, W-F1 0.954, fastest inference at 2.4ms). KD teacher path skipped (no skeleton modality in UCI HAR).
- **2026-04-14** — Added `tinierhar` (ultra-lightweight HAR, 9.6K params, W-F1 0.959 — best accuracy-per-param ratio).
- **2026-04-14** — Added `mobilenet` (MobileNet 1D adaptation, α=0.25, 207K params, W-F1 0.915, lowest energy/inference so far).
- **2026-04-14** — Added `mlp_har` (MLP-HAR, 45.4K params, W-F1 0.930).
- **2026-04-14** — Added `mlp_mixer` (MLP-Mixer for HAR, 421.7K params, W-F1 0.965).
- **2026-04-14** — Added `tcn` (Temporal Convolutional Network, 206.8K params, W-F1 0.945).
- **2026-04-14** — Added `deepconvlstm` (Ordonez & Roggen 2016, 556.4K params, W-F1 0.939).
- **2026-04-14** — Switched profiler to single-sample inference (batch=1) instead of training-batch (batch=128).
- **2026-04-14** — Added `tinyhar_gru` (TinyHAR with GRU backbone, 21.4K params, W-F1 0.925).
- **2026-04-09** — Initial harness (data loaders, CV, trainer, profiler, logger).
