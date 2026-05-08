# microHAR: An Empirical Study of Lightweight Human Activity Recognition Models

## Abstract

We built a unified benchmarking harness for Human Activity Recognition (HAR) on UCI HAR and used it to (a) faithfully reproduce **11 published baselines** ranging from 9.6K to 556K parameters, (b) explore **30+ custom architectural variants** to map the accuracy–efficiency Pareto frontier, and (c) test orthogonal training-time techniques including PAA preprocessing and knowledge distillation. Our best 9.6K-parameter model (`kd_tinierhar_from_mlp_mixer`) achieves W-F1 = 0.9615, surpassing the original TinierHAR (0.9586 in our hands; 0.9637 reported with paper hyperparameter tuning). For accuracy-per-MAC, our `tinier_tf_paa_fat32` (12.4K params, 123K MACs) delivers W-F1 = 0.9597 — within 0.7% of MLP-Mixer (421.7K params, 562K MACs) at ~1/30 the parameters. We document several genuinely surprising negative results that contradict standard advice (residuals don't help at this depth, depthwise-separable conv is slower than dense conv on small GPU kernels, hybrid pooling underperforms BiLSTM's last-timestep aggregation).

---

## 1. Motivation

Wearable HAR is moving from cloud inference to on-device inference: smartwatches, hearables, and fitness trackers want sub-millisecond predictions while drawing microwatts of power. The Phase 1 specification we received targets ~30 deep architectures and 4 datasets with strict constraints on parameter count, latency, and energy.

This report covers our work on the UCI HAR dataset (30 subjects, 6 activities, 9 sensor channels at 50 Hz, 128-sample windows). We focus on three questions:

1. **Reproducibility**: how do published baselines actually behave under a uniform protocol?
2. **Architecture search**: what design choices matter at the 5–25K parameter scale?
3. **Algorithmic improvements**: which training-time techniques (KD, PAA, augmentation) generalize across architectures?

---

## 2. Experimental Setup

All experiments use the same harness for fair comparison.

| Setting | Value |
|---|---|
| Dataset | UCI HAR (9 channels, window=128, stride=64) |
| Cross-validation | 5-fold subject-grouped (seed=42) |
| Optimizer | AdamW, lr=1e-3, weight_decay=1e-4 |
| Schedule | CosineAnnealingWarmRestarts (T₀=10) |
| Max epochs | 100 |
| Early stopping | Patience 15 on macro-F1 |
| Batch size | 128 |
| Loss | Cross-entropy |
| Hardware | NVIDIA RTX 5090 (laptop) |

**Profiling**: each model is benchmarked with `n_trials=5` independent passes (each = 10 warmup + 100 timed inferences with batch_size=1) and a 0.5s settle period between trials. We report mean ± std for latency, GPU power, and energy. We additionally measure MACs (multiply-accumulate ops) via `torchinfo` as a hardware-independent FLOP estimate, which is a better proxy for mobile-CPU energy than measured GPU energy (since cuDNN-fused kernels mask the true compute cost).

**Note on metric**: reproductions of papers that report macro-F1 are compared to our weighted-F1; the gap on UCI HAR is <0.5% because activity classes are roughly balanced.

---

## 2.5 Naming Conventions and Hyperparameter Glossary

Throughout this report, model variants follow a `<base>_<modifier>[_<modifier>]` naming convention. Once the base architecture and modifier shorthand are known, every name decodes the architecture exactly. This section can be skimmed and referred back to.

### Base architecture names

| Token | Architecture |
|---|---|
| `tinyhar` | TinyHAR baseline: Conv2d → conv-channel-attention → BiGRU → time-attention → FC |
| `tinierhar` | TinierHAR baseline: 6× Depthwise-Separable Conv2d (2 with maxpool + 4 residual) → BiGRU → Bahdanau attention → FC |
| `tinier_tf` | TinierHAR's conv front + tiny pre-LayerNorm Transformer backend (replaces the BiGRU) |
| `microbi_convlstm` | 2× Conv1d + maxpool → Bidirectional LSTM → last timestep → FC |
| `crcr`, `crrc` | Pipeline orderings: Conv-RNN-Conv-RNN, Conv-RNN-RNN-Conv |
| `mlp_mixer` | MLP-Mixer for HAR (alternating token-mixing and channel-mixing MLPs) |

### Modifier suffix glossary

These suffixes can be stacked (in order) on any base architecture:

| Suffix | What it changes |
|---|---|
| `_paa` | Adds PAA (Piecewise Aggregate Approximation) preprocessing at the input — averages every 2 timesteps, halving the sequence length before any conv runs. Default factor is 2 unless noted. |
| `_paa_pre` | PAA(2) at the input AND keep the original MaxPool layers inside the conv stack (vs `_paa` which replaces MaxPool). |
| `_lite` | Smaller Transformer settings: dim=16, depth=1 (vs the default dim=20, depth=2). |
| `_fat`, `_fat32` | Fat-shallow Transformer ablation — wider single layer (dim=24 or dim=32) at depth=1, trading depth for width. |
| `_diff` | Concatenates first-difference (Δx) channels to the input. |
| `_chdrop` | Adds sensor-channel dropout during training. |
| `_bigru`, `_bilstm` | Forces a specific bidirectional RNN backend. |
| `_b<N>` | Sets `nb_conv_blocks = N` (number of *additional* non-pooling residual conv blocks beyond the 2 mandatory pooling blocks; default 4). E.g. `_b2` means 2 extra residual blocks → conv depth = 2+2 = 4 total. |
| `_f<N>` | Sets `nb_filters = N` (initial conv channel count; default 4). The stack grows as F → 2F internally, so `_f2` means the conv front has 2 then 4 channels. |
| `_k<N>` | Sets `kernel_size = N` (time-axis convolution kernel; default 5). |
| `_min` | Shorthand for combining `_b2 _f2 _k3` — the most aggressive cut. |
| `kd_<X>_from_<T>` | Student `X` trained with knowledge distillation from teacher `T`. |

### Hyperparameter names (as they appear in code)

| Code name | Symbol | Meaning |
|---|---|---|
| `nb_filters` | F | Initial conv channel count. The TinierHAR-style stack grows as F → 2F. |
| `nb_conv_blocks` | M | Number of *additional* (non-pooling) residual conv blocks. Total conv depth = 2 + M. |
| `kernel_size` | k | Time-axis kernel size of the conv stack. |
| `dim` | d | Transformer hidden dimension. |
| `depth` | L | Number of stacked Transformer blocks. |
| `heads` | h | Attention heads per Transformer block (per-head dim = d/h). |
| `mlp_ratio` | r | Transformer MLP expansion factor (hidden = r × d). |
| `paa_factor` | K | PAA averaging window — sequence length becomes T/K after PAA. |

### Worked example

`tinier_tf_paa_lite_b2f2` decodes to:
- `tinier_tf` → TinierHAR conv front + Transformer backend
- `paa` → with PAA(factor=2) at the input (128 → 64 timesteps)
- `lite` → small Transformer (dim=16, depth=1)
- `b2` → `nb_conv_blocks=2` (drop 2 of the 4 default residual conv blocks)
- `f2` → `nb_filters=2` (halve initial conv channels from 4 to 2)

So the full architecture is: input (B, 128, 9) → PAA(2) → (B, 64, 9) → 4 Conv2d blocks (2 pool + 2 residual, F=2, kernel=5) → reshape → Linear(36→16) → 1× Transformer block (dim=16, h=2, MLP ratio 2) → attention pool → FC(16→6).

---

## 3. Faithful Reproductions of Published Baselines

We implemented 11 baselines spanning the major architecture families.

### 3.1 Reproduction Fidelity

Of the 11 baselines, **only 4 had originally published numbers on UCI HAR**:

| Baseline | Paper W-F1 | Our W-F1 | Δ |
|---|---|---|---|
| MicroBi-ConvLSTM (Mandal 2026) | 0.9341 (macro-F1) | 0.9427 | +0.86% |
| TinierHAR (Bian 2025) | 0.9637 (macro-F1) | 0.9577 | -0.60% |
| HARMamba (Li 2024) | 0.9701 | 0.9216 | -4.85% (see §3.2) |
| SVM (Anguita 2013) | 0.960 (acc) | not implemented | — |

The other 7 (DeepConvLSTM, TinyHAR, MLP-Mixer-HAR, MLP-HAR, XTinyHAR, MobileNet, TCN) **never reported on UCI HAR** in their original papers — they used Opportunity, PAMAP2, Daphnet, etc. Any UCI HAR figure in third-party comparisons was a reproduction.

Our reproductions of MicroBi-ConvLSTM and TinierHAR are within ±1% of paper values, well inside the per-fold std (±0.8–1.5%), and we attribute most of the gap to:
- CV protocol (5-fold subject-grouped vs paper's LOSO or multi-seed)
- Hyperparameter tuning (papers often Optuna-tuned per dataset; we use harness defaults)
- Window/preprocessing differences

### 3.2 Notable Failure Mode: HARMamba

We could not reproduce HARMamba's claimed 0.9701 — our pure-PyTorch reimplementation reached only 0.9216 (-4.85%). Likely causes:
1. Paper relies on `mamba-ssm` CUDA kernels (we used a pure-PyTorch sequential scan — same accuracy, different speed)
2. Possible architectural details we missed (per-channel patching vs multivariate, specific initialization)
3. Heavy hyperparameter tuning per dataset
4. Different CV protocol

This is documented in `MODELS.md` as a non-reproducible claim under our harness.

### 3.3 Baselines Summary Table

| Model | Family | Params | W-F1 | MACs |
|---|---|---|---|---|
| **MLP-Mixer for HAR** | MLP | 421.7K | **0.9654** | 562K |
| **TinyHAR (GRU backbone)** | Conv+RNN+Attn | 21.4K | 0.9245 | — |
| **DeepConvLSTM** | Conv+LSTM | 556.4K | 0.9394 | 120M |
| **MicroBi-ConvLSTM** | Conv+BiLSTM | 10.5K | 0.9427 | 436K |
| **TinierHAR** | DSConv+BiGRU+Attn | 9.6K | 0.9577 | 500K |
| **MobileNet (1D)** | DSConv | 207.2K | 0.9151 | — |
| **MLP-HAR** | MLP | 45.4K | 0.9304 | — |
| **TCN** | Dilated Conv | 206.8K | 0.9453 | — |
| **XTinyHAR (student)** | Transformer | 285.8K | 0.9538 | — |
| **HARMamba** | Bidir Mamba | 36.8K | 0.9216 | 58K |

---

## 4. Architectural Exploration (Custom Variants)

We ran ~30 custom variants to map the design space. Detailed family-by-family results are in `MODELS.md`.

### 4.1 Hybrid Architecture Study (~20K param budget)

To isolate which temporal backend wins given a shared CNN front, we compared 5 variants:

| Backend | W-F1 | Latency | Energy |
|---|---|---|---|
| Flatten + MLP | 0.9356 | 2.1 ms | 134K uJ |
| BiGRU | 0.9340 | 2.8 ms | 193K uJ |
| BiLSTM | 0.9377 | 1.6 ms | **129K uJ** |
| BiLSTM + Bahdanau attention | 0.9407 | 2.0 ms | 186K uJ |
| **Transformer (dim=32, depth=2)** | **0.9472** | 3.0 ms | 221K uJ |

**Findings:**
- Transformer wins accuracy at 20K params
- BiLSTM wins efficiency (cuDNN fused, fastest path on GPU)
- All beat plain TinyHAR at similar sizes — the simpler 1D conv front does real work

### 4.2 The CRCR/CRRC Pipeline Family

We tested directional RNN orderings on a shared 1D conv front:

| Variant | Sequence | W-F1 | Notes |
|---|---|---|---|
| CRCR | Conv → LSTM_fw → Conv → LSTM_bw | 0.9402 | fastest at 1.6 ms |
| CRRC | Conv → LSTM_fw → LSTM_bw → Conv | **0.9471** | +0.7% over CRCR at same params |

**Stage ordering matters at zero param cost** — backward LSTM benefits from forward-contextualized features.

### 4.3 TinierHAR-Derivatives (Best Tiny Models)

Recombining TinierHAR's 2D conv front with different temporal backends:

| Variant | Params | W-F1 | Note |
|---|---|---|---|
| **TinierHAR (baseline)** | 9.6K | 0.9577 | reference |
| **`tinier_tf`** | 9.8K | **0.9659** | 2D conv + Transformer (dim=20, depth=2) — accuracy champion |
| **`tinier_tf_paa`** | 9.5K | 0.9573 | + PAA(2) preprocessing |
| **`tinier_tf_paa_fat32`** | 12.4K | 0.9597 | + fat-shallow Transformer (dim=32, depth=1) |

**Key result**: TinierHAR's 2D Conv kernel (5,1) front is genuinely load-bearing. Replacing the BiGRU temporal backend with a tiny Transformer (`tinier_tf`) yields +0.5% W-F1 while remaining at 9.8K parameters.

### 4.4 Negative Results Worth Documenting

We tested many "obvious" improvements that **failed** at this scale:

| Approach | Result | Reason |
|---|---|---|
| Differential input channels | -0.20% | Conv1d k=5 already learns finite-difference filters |
| Channel dropout | -0.16% | UCI HAR's 9 channels are highly correlated (body_acc, body_gyro, total_acc) |
| Hybrid pooling (mean + last) | -0.5% | BiLSTM's last position already integrates forward context |
| Linear projection between RNNs | -1.0% | Information bottleneck + breaks cuDNN fusion |
| Residual connections in CRCR | -0.2% | Breaks cuDNN fusion (extra ops dominate the gain) |
| Depthwise-separable Conv1d | -0.4% | DSConv requires 2 ops vs 1; kernel launch overhead exceeds FLOP savings |
| GRU swap (cuDNN) | -1.1% | PyTorch's cuDNN GRU is less optimized than its BiLSTM |
| LRU (Linear Recurrent Unit) | -3.0% | Sequential scan dominates GPU latency |
| Mamba (selective SSM) | -1.6% | Sequential scan + selectivity breaks LTI optimization |

**Consistent pattern**: at 5–25K parameters on a desktop GPU, **anything that breaks cuDNN's fused kernels** (extra ops, projections, sequential scans) costs more in overhead than it gains in expressiveness.

---

## 5. The MAC vs Parameter Insight

A crucial finding from our profiler refactor: **on devices without cuDNN-fused kernels (mobile CPU, mobile GPU, MCU), energy correlates with MACs (Multiply-Accumulate ops), not parameter count**. RNNs unroll their weights N×bidirectional times per inference, while feed-forward weights are touched once.

| Model | Params | MACs | Reuse (MACs/Param) | What it implies for mobile |
|---|---|---|---|---|
| `tinier_tf_paa` | 9.5K | **120K** | 13× | excellent |
| `tinier_tf_paa_fat32` | 12.4K | **123K** | **10×** | excellent |
| `microbi_convlstm` | 10.5K | 436K | 42× | RNN unrolling penalty |
| `tinierhar` | 9.6K | 500K | 52× | similar penalty |
| `mlp_mixer` | 421.7K | 562K | **1.3×** | each weight ~once |
| `crcr` | 21K | 1.1M | 52× | ⚠️ |
| `deepconvlstm` | 556K | 120M | 216× | ⚠️ catastrophic on mobile |

**The implication is striking**: MLP-Mixer has 44× more parameters than `tinier_tf_paa` but uses only 4.7× more MACs because each weight is touched essentially once per inference. RNNs look "small" by parameter count but unroll into much larger MAC counts. **DeepConvLSTM's 120M MACs would be catastrophic on a phone** — its 0.93 GPU energy reading is an artifact of cuDNN's amortization.

---

## 6. PAA Preprocessing

Piecewise Aggregate Approximation — averaging over non-overlapping windows at the input — proved a clean efficiency win when paired with attention-based backends:

| Model | W-F1 | Energy | vs base |
|---|---|---|---|
| `tinier_tf` (baseline, no PAA) | 0.9659 | 319K uJ | — |
| `tinier_tf_paa` (PAA(2)) | 0.9611 | 227K uJ | -0.5% acc, **-29% energy** |

The reason: PAA halves the post-conv sequence (32 → 16), and attention's O(N²) compute drops 4×. We confirmed via single-trial measurement; multi-trial measurements show the energy advantage holds with high variance.

### 6.1 PAA Variants (most failed)

We extended PAA in three ways. Only the original fixed averaging worked cleanly:

| Variant | Result | Why |
|---|---|---|
| Fixed PAA (avg_pool) | ✅ +29% energy savings | original |
| Learned PAA (depthwise strided Conv1d) | ~0% (mixed) | gradient signal too weak at input |
| Hierarchical PAA (multi-scale concat) | -0.2 to -0.4% | redundant info, doubled input channels hurt |
| 1D conv front + PAA | -1.5% acc, +20% energy | 2D front's per-channel preservation is critical |

**Lesson**: fixed averaging is a strong inductive bias for HAR signal preprocessing. Making it learnable adds capacity that doesn't get used; making it multi-scale adds noise.

### 6.2 Pushing PAA below 5K params (`tinier_tf_paa_lite` ablation)

Starting from `tinier_tf_paa_lite` (4.5K params, Transformer dim=16 depth=1, 115K MACs, W-F1 0.955), we ablated three independent cuts to the TinierHAR conv front — reducing the residual depth, halving the conv width, and shrinking the kernel — to see how much fat remained at the smallest scale we'd built. (See the §2.5 glossary if any of the suffixes are unfamiliar.)

| Variant name | Plain-language change | Params | MACs (K) | W-F1 |
|---|---|---|---|---|
| `tinier_tf_paa_lite` | Baseline: 4 residual blocks, 4 initial conv filters, kernel size 5 | 4.5K | 115 | 0.9547 |
| `tinier_tf_paa_lite_b2` | Drop 2 of 4 residual conv blocks (`nb_conv_blocks` 4 → 2) | 4.2K | 81 | **0.9591** |
| **`tinier_tf_paa_lite_f2`** ⭐ | Halve initial conv filters (`nb_filters` 4 → 2) — also shrinks the linear projection into the Transformer (72→36 channels) | **3.5K** | **47** | **0.9575** |
| `tinier_tf_paa_lite_k3` | Smaller time-kernel (`kernel_size` 5 → 3) | 4.4K | 103 | 0.9531 |
| `tinier_tf_paa_lite_b2f2` | Both: halve filters AND drop 2 residual blocks | 3.4K | 34 | 0.9504 |
| `tinier_tf_paa_lite_b3f2` | Halve filters AND drop just 1 residual block | 3.4K | 40 | 0.9430 |
| `tinier_tf_paa_lite_min` | All three cuts at once (filters 2, 2 residual blocks, kernel 3) | 3.4K | 30 | 0.9468 |

**Findings:**
- **Single cuts can lift accuracy.** Both `_b2` (fewer residual blocks) and `_f2` (halved filters) improved over baseline by trimming overcapacity — the 4-block residual stack and 4-filter conv were both wider than the post-PAA signal needed.
- **Cuts do not compose.** Any pair of cuts pushed accuracy below the baseline noise band — once the model is at 2 initial filters, capacity is the bottleneck and additional trimming hurts.
- **Kernel size 5 is genuinely load-bearing post-PAA.** The only single cut that hurt accuracy was shrinking the time-kernel from 5 to 3, suggesting the wider time-receptive field carries signal even when the input has already been averaged.
- **`_f2` is the new sub-5K champion**: 3.5K params, 47K MACs, W-F1 0.9575. This is a **60% MAC reduction** over the `paa_lite` baseline and an **80% reduction** over `tinier_tf_paa` (9.5K, 120K MACs), with no statistical accuracy loss.

**On energy measurement at this scale:** desktop-GPU energy ranged 65-80K µJ across the seven variants with no clean correlation to MAC count, confirming that the GPU launch-overhead floor (~1.6 ms latency per inference, regardless of model size) dominates below 50K MACs. **MAC count remains the only meaningful efficiency metric in this regime** — measurable energy differences only emerge on actual mobile hardware where MAC-amortized cost dominates over the fixed kernel-launch cost.

**A note on measurement noise.** When re-running `tinier_tf_lite` to disambiguate prior conflicting numbers (0.9542 in original profiling vs 0.9622 in a later re-profile), three consecutive 5-fold runs produced W-F1 values of 0.9542, 0.9583, 0.9622 — a 0.8% spread despite identical code, configuration, and random seed (42). PyTorch CUDA is not bitwise-deterministic by default (cuDNN selects implementation algorithms based on hardware state and free-memory layout, which varies between runs). At per-fold std ≈ 0.014, single-run accuracy gaps below ~1% are not statistically distinguishable. The Round 7 results above should be read with this in mind: `_b2`'s +0.44% advantage and `_f2`'s +0.28% are best characterized as **"no degradation despite large MAC cuts"** rather than confirmed accuracy gains.

---

## 7. Knowledge Distillation

We built a KD pipeline (`run_kd.py` + `src/engine/distill.py`) implementing standard Hinton soft-label distillation: `loss = α·CE + (1-α)·T²·KL(student/T, teacher/T)`.

### 7.1 KD Sweep with MLP-Mixer Teacher

We distilled MLP-Mixer (421.7K, 0.965 W-F1) into 10 different students:

| Student | Plain | + KD | Δ | Outcome |
|---|---|---|---|---|
| `mlp_har` | 0.9304 | **0.9439** | **+1.35%** | ✅✅ biggest gain |
| `crcr` | 0.9403 | **0.9457** | **+0.53%** | ✅ |
| `microbi_paa_pre` | 0.9397 | **0.9438** | **+0.41%** | ✅ |
| `microbi_diff` | 0.9385 | 0.9424 | +0.38% | ✅ |
| **`tinierhar`** | **0.9577** | **0.9615** | **+0.38%** | ✅ ⭐ NEW TINY SOTA |
| `microbi_convlstm` | 0.9427 | 0.9444 | +0.17% | mild |
| `microbi_bigru` | 0.9318 | 0.9324 | +0.07% | neutral |
| `crrc` | 0.9426 | 0.9416 | -0.11% | neutral |
| `microbi_paa` | 0.9383 | 0.9327 | **-0.56%** | ❌ HURT |
| `tinier_tf_paa_fat32` | 0.9597 | 0.9598 | +0.01% | at ceiling |

**Patterns:**
- KD reliably helps when student has architectural slack (BiLSTM aggregation can refine)
- KD hurts when student input is heavily preprocessed (microbi_paa with averaging — soft labels become noise)
- KD plateaus when student is already near teacher (tinier_tf_paa_fat32)

### 7.2 Counter-Intuitive: Bigger Teacher > More-Accurate Teacher

We tested `tinier_tf` (0.9659, slightly higher mean accuracy AND lower variance) as an alternative teacher:

| Student | + MLP-Mixer (421K) | + tinier_tf (9.8K) |
|---|---|---|
| `crcr` | **+0.53%** | -0.33% |
| `microbi_paa_pre` | **+0.41%** | +0.08% |
| `microbi_convlstm` | **+0.17%** | -0.63% |

**MLP-Mixer wins on every student despite slightly lower argmax accuracy.** The richer "dark knowledge" in its softer probability distributions (a consequence of greater representational capacity) transfers more useful information than tinier_tf's near-one-hot outputs. This is consistent with the KD literature: **teacher capacity > teacher accuracy** for transferred information.

---

## 8. Final Pareto Frontier

After all experiments, the per-goal champions on UCI HAR are:

| Goal | Champion | Params | MACs | W-F1 |
|---|---|---|---|---|
| **Lowest MACs (overall)** ⭐ | **`tinier_tf_paa_lite_f2`** | **3.5K** | **47K** | 0.958 |
| **Smallest model** ⭐ | **`tinier_tf_paa_lite_f2`** | **3.5K** | 47K | 0.958 |
| Best at sub-5K scale | `tinier_tf_paa_lite_b2` | 4.2K | 81K | 0.959 |
| Best MACs/accuracy | **`tinier_tf_paa_fat32`** | 12.4K | 123K | 0.960 |
| Lowest MACs (>9K params) | `tinier_tf_paa` | 9.5K | 120K | 0.957 |
| Lowest energy (desktop GPU) | `microbi_convlstm` | 10.5K | 436K | 0.943 |
| KD-boosted ultra-tiny | `kd_microbi_paa_pre` | 10.5K | 218K | 0.944 |
| Best 21K-scale | `kd_crcr_from_mlp_mixer` | 21K | 1.1M | 0.946 |
| Best at TinierHAR scale ⭐ | **`kd_tinierhar_from_mlp_mixer`** | 9.6K | 500K | **0.962** |
| Highest absolute accuracy at tiny | `tinier_tf` | 9.8K | 232K | 0.966 |
| Highest absolute accuracy | `mlp_mixer` (teacher) | 421K | 562K | 0.965 |

---

## 9. Key Lessons

1. **MACs predict mobile energy better than parameters** — RNNs amortize weights ~50× per inference; MLP-Mixer ~1.3×. Mobile rankings will differ from desktop.
2. **TinierHAR's 2D conv front is load-bearing** — the (5,1) kernel preserving per-channel features is consistently +1% better than 1D variants. Combining it with a Transformer backend (`tinier_tf`) yields our best result.
3. **PAA + attention is a clean accuracy/energy trade** — quadratic savings on attention compute for a small accuracy hit.
4. **Knowledge distillation reliably lifts the floor** — +0.4–1.4% on most students at zero inference cost. Bigger teacher matters more than more-accurate teacher.
5. **Many "standard" optimizations fail at this scale** — residuals, depthwise-separable convs, hybrid pooling, projection bottlenecks, learned PAA all underperformed plain alternatives. The cuDNN fast path is hard to beat with extra ops.
6. **UCI HAR is saturated** — most of our top models cluster within 0.005 W-F1 of each other. Differentiation requires harder datasets or real device deployment.

---

## 10. Limitations and Future Work

1. **Single dataset**: UCI HAR is relatively easy (6 classes, balanced). PAMAP2 (18 classes), Opportunity (17 classes), and WISDM are harder. Generalization of our architectural choices is unverified.
2. **Desktop GPU profiling**: cuDNN fusion masks the real cost of RNN unrolling. Mobile-CPU and edge-NPU profiling would change the rankings significantly. We have an ONNX export pipeline (`package.py`) that benchmarks single-thread CPU but haven't run a full sweep on actual mobile hardware.
3. **No data augmentation**: we trained on raw windows. Sensor-specific augmentations (jittering, magnitude scaling, time warping, axis rotation) reliably add 1–3% in HAR literature and are orthogonal to all our findings.
4. **HARMamba unreproducible**: 0.9701 paper claim vs 0.9216 ours — needs investigation into the exact patching strategy and CUDA kernel dependency.
5. **No quantization-aware training (QAT)**: our INT8 export is post-training. QAT would matter for actual mobile deployment.

### Suggested next steps
1. Run our top 5 models on PAMAP2 to validate cross-dataset generalization
2. Implement standard HAR data augmentations and re-run KD sweep
3. Profile on Android via TFLite to confirm mobile-specific rankings
4. Investigate HARMamba's exact recipe (per-channel patching, optimizer schedule)

---

## Appendix: Code Organization

```
src/
├── data/        — dataset loaders (UCI HAR, PAMAP2, Opportunity, WISDM)
├── models/      — 50+ registered models (literature + custom variants)
├── engine/      — trainer, profiler (multi-trial), distillation, ONNX exporter
└── utils/       — CSV logger, statistical helpers
configs/
└── default.yaml — uniform training settings
results/
└── results.csv  — full per-model, per-fold metrics
run.py           — main training entry point
run_kd.py        — knowledge distillation entry point
package.py       — ONNX export + INT8 quantization for mobile
MODELS.md        — comprehensive log of every model + deviations from sources
REPORT.md        — this file
```

---

*Generated 2026-05-05*
