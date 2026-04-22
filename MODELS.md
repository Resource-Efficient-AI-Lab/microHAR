# Model Implementation Log

Tracks every model registered in the harness, its source, and any **deviations** from the reference implementation or paper. Use this to judge whether head-to-head comparisons are fair.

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

## Changelog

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
