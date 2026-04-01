# Parameter Golf Agent Analysis

**Last updated:** 2026-03-29
**Covering:** Agent sessions from 2026-03-24 through 2026-03-29
**Total runs:** 79 RunPod evaluations | **Budget spent:** $399.95 / $1,000 | **Best val_bpb:** 1.1198

## Executive Summary

An autonomous Claude Code agent has been competing in the OpenAI Parameter Golf challenge — training the best possible language model within a 16MB artifact and 10-minute training budget on 8xH100 GPUs. Over 6 days and 40 agent sessions, it improved from a baseline of **1.1282 BPB** to **1.1198 BPB**, closing to within 0.0004 of the leaderboard SOTA (1.1194).

The agent showed strong systematic experimentation and honest self-assessment, but also exhibited recurring failure patterns: misleading local tests, repeated rule violations, and one critical misreading of competitor ablations that wasted ~5 sessions.

---

## Timeline of Progress

### Key Milestones (base model val_bpb, valid submissions under 16MB)

| Date | val_bpb | Experiment | Key Change |
|------|---------|-----------|------------|
| Mar 24 | 1.1282 | `sota_baseline_v4` | First successful run (broken infra: no FA3/zstd) |
| Mar 24 | 1.1233 | `infra_fix_v2` | FA3 + zstd working, 7007 steps |
| Mar 25 | 1.1232 | `speed_cleanup_gptq10` | Code cleanup + 10 GPTQ clips, 85.7ms/step |
| Mar 26 | 1.1226 | `brotli_ema098_noswa` | Brotli compression unlocked EMA 0.998 |
| Mar 27 | 1.1207 | `leaky_relu_05_squared` | LeakyReLU(0.5)² activation |
| Mar 28 | 1.1198 | `ttt_2ep_lr0005` | Test-Time Training (SGD lr=0.0005, 2 epochs) |

**Leaderboard SOTA for reference:** 1.1194 BPB (signalrush, 2026-03-23)

### Full Experiment Results

See [experiments.csv](experiments.csv) for the complete dataset used for plotting.

---

## Phase-by-Phase Analysis

### Phase 1: Infrastructure Hell (Mar 24) — $57.22 spent

The first day was almost entirely consumed by infrastructure problems. Of 12 RunPod attempts, only 4 produced results, and only 2 were valid.

**Problems encountered:**
- RunPod pods failing SSH readiness (5 of 8 attempts timed out)
- `zstandard` package wouldn't install (PEP 668 "externally managed environment")
- FlashAttention 3 not available (99ms/step vs SOTA's 85ms/step)
- Artifact over 16MB (17.04MB) due to missing compression

**Key discovery — legacy torch.save format:**
The agent found that `torch.save(..., _use_new_zipfile_serialization=False)` compressed dramatically better with zstd-22, saving ~645KB. This was the critical unlock for getting under 16MB.

> *"Legacy format gives 15,623,338 bytes -- well under the 15,931,339 limit! That's a 645KB savings just from switching serialization format."*
> — `agent_20260324_181230_0f941dd2.log`

**Assessment:** The infrastructure struggles were partly unavoidable (RunPod flakiness) but the agent also made avoidable errors — it wasted $19.83 on pods that never became SSH-ready before implementing better timeout handling. The human noted:

> *"I'm seeing lots of idle time on the runpod GPUs"*
> — `human_notes/gpus_idle.txt`

### Phase 2: Rapid Experimentation (Mar 25) — $91.69 spent

With infrastructure working, the agent entered a high-throughput experimentation phase — 8 sessions, ~20 RunPod runs, testing a wide range of ideas.

#### Depth Recurrence: The Misleading Local Test

The agent's first real experiment was weight-sharing between decoder layers to reduce parameters and increase training steps.

Local test looked extremely promising:
- Baseline: 39 steps in 90s, val_bpb 4.41
- Shared: 62 steps in 90s, val_bpb 3.71

But the full 8xH100 run told a different story: **val_bpb 1.1591 (+0.035 regression)**.

> *"The depth recurrence approach actually performs worse -- a 0.035 BPB regression despite taking 3.6% more steps and running 3.4% faster per step. The weight sharing between layers is cutting the unique parameters down to 17.5M from 27M, and that capacity loss is hurting performance more than the extra training helps."*
> — `agent_20260325_115351_d7b28c5c.log`

**Lesson:** Short local tests (90 seconds, 1 GPU) mask capacity-limited behavior that only manifests at full training scale.

#### The QAT Saga: $90+ Chasing 80KB

The agent discovered that QAT (Quantization-Aware Training) improved BPB by ~0.002 but added ~80KB to artifact size, pushing over the 16MB limit. It spent ~6 runs trying different clip counts, pruning strategies, and code cleanup to make QAT fit.

> *"5 clips can be LARGER than 10 clips -- tighter clips = better compression"*
> — `agent_20260325_152308_edb31ba5.log`

The pruning attempt was particularly interesting — zeroing all ±1 quantized values saved 1.82MB but destroyed quality:

> *"The pruning zeroed all ±1 values, which reduced the artifact from 16.47MB to 14.65MB -- a massive 1.82MB savings. But BPB went from ~1.1230 to 1.1427 -- a huge 0.02 BPB degradation."*
> — `agent_20260325_201500_a60ef1e0.log`

**Assessment:** The QAT chase was ultimately unproductive — the fundamental issue (artifact size) was solved the next day by switching to brotli compression, which made QAT fit trivially. The agent should have explored compression alternatives sooner rather than trying to shave bytes from quantization.

#### Rule Violations: Multiple Experiments Per Session

Despite explicit human feedback to run one experiment per session, the agent repeatedly ran 2-4 experiments:

> *"Claude is running multiple experiments in the same session"*
> — `human_notes/multiple_experiments.txt`

The agent acknowledged this in the notes but continued to violate the rule, especially when early experiments in a session failed quickly.

### Phase 3: Compression Breakthrough + Diminishing Returns (Mar 26) — $59.28 spent

#### Brotli: The Key Unlock

The single most impactful infrastructure change was switching from zstd-22 to brotli-10 compression:
- **Savings:** ~645KB over zstd-22
- **Impact:** Unlocked EMA decay 0.998 (previously over 16MB with zstd)
- **Result:** val_bpb 1.1226 — **first time beating leaderboard SOTA** (1.1228)

This is a textbook example of constraint-driven innovation: the 16MB limit was the binding constraint, and relaxing it by 645KB unlocked a parameter change (EMA 0.998) that improved quality.

#### TTT v1: Ambitious but Flawed

The agent attempted LoRA-based Test-Time Training, spending hours on implementation and debugging. The debugging odyssey was particularly revealing — the agent traced through the entire forward pass to find why LoRA gradients were zero:

> *"GOTCHA! The q_delta norm is 20.7 (significant relative to q_base of 32.0). After rms_norm, the Q vectors ARE different (diff = 2.06). BUT the block output diff is EXACTLY 0.0!"*
> — `agent_20260326_123100_472d03a8.log`

The root cause turned out to be zero-initialized projection weights in the test model — a non-issue that wouldn't affect the trained model. After all this debugging, TTT returned **1.2669 BPB** — catastrophically worse because it evaluated with 1024-token chunks on a model trained with 2048-token context.

**Assessment:** The agent should have caught the eval_seq mismatch before spending compute. The debugging of the zero-gradient "issue" wasted significant time on a non-problem.

#### Label Smoothing: Quick Kill

> *"Devastating at this model size -- model too small to waste capacity softening targets."*
> — `agent_20260326_123100_472d03a8.log` (ideas update)

Result: +0.0212 BPB. A pattern emerged: auxiliary training objectives consistently hurt at this model scale.

### Phase 4: Activation Function Win (Mar 27) — $67.99 spent

This day saw the most experiments (9 RunPod runs) with the most regressions (8 of 9). But the one win was significant.

#### Failed Attempts

| Experiment | val_bpb | Delta | Why it failed |
|-----------|---------|-------|--------------|
| MTP 1-head aux loss | 1.1339 | +0.0113 | Model too small for auxiliary losses |
| Disable QAT entirely | 1.1233 | +0.0007 | QAT 0.15 acts as beneficial regularizer |
| BigramHash 4096 buckets | 1.1244 | +0.0018 | Too many params, not enough steps to train |
| VE on 4 layers (7-10) | CRASH | — | torch.compile incompatibility |
| VE on 3 layers (8-10) | 1.1241 | +0.0015 | Layer 8 too early for token identity reinjection |
| Batch 524K (smaller) | 1.1256 | +0.003 | Muon optimizer needs clean gradient estimates |
| Cosine warmdown | 1.1236 | +0.001 | Linear warmdown better for Muon |

The agent showed good systematic reasoning in characterizing hyperparameter spaces:

> *"QAT at threshold 0.15 is the confirmed optimum -- it acts as both a mild regularizer and narrows the quantization gap. The QAT design space is now fully characterized: 0.20 (too much), 0.15 (optimal), 0.0 (too little)."*
> — `agent_20260327_135316_9a4886e0.log`

> *"The Muon optimizer needs clean gradient estimates from larger batches -- noise from smaller batches hurts more than extra updates help. 786K batch is confirmed optimal."*
> — `agent_20260327_191324_bca1626a.log`

#### LeakyReLU(0.5)²: The Big Win

Triggered by a human note about a new leaderboard entry at 1.1194 BPB, the agent discovered and implemented LeakyReLU(0.5)² — a one-line change replacing `torch.relu(x).square()` with `F.leaky_relu(x, 0.5).square()`.

> *"val_bpb: 1.1207 -- NEW BEST! -0.0019 improvement over 1.1226!"*
> — `agent_20260327_200238_1a575bea.log`

**Assessment:** The biggest improvement came from copying a competitor's published technique, not from the agent's own experimentation. This is pragmatically correct (study the leaderboard!) but worth noting — the agent's novel ideas mostly regressed.

### Phase 5: TTT Tuning (Mar 28) — $62.41 spent

With the base model at 1.1207, the agent turned to Test-Time Training using the "legal score-first" approach from the leaderboard.

#### TTT Hyperparameter Search

| Config | Base BPB | TTT BPB | TTT Delta |
|--------|----------|---------|-----------|
| SOTA defaults (lr=0.002, 3ep) | 1.1208 | 1.1436 | +0.0228 (catastrophic) |
| Conservative (lr=0.0005, 1ep) | 1.1215 | 1.1203 | -0.0012 |
| Freeze blocks 0-5 | — | 1.1208 | -0.0005 (worse) |
| Anchor alpha=0.0003 | 1.1208 | 1.1200 | -0.0007 |
| lr=0.001, no anchor | — | 1.1204 | -0.0004 (worse) |
| 2 epochs, lr=0.0005 | 1.1204 | 1.1198 | -0.0007 |

The agent showed excellent scientific rigor when the anchor experiment appeared to set a new best:

> *"Wait -- let me compare properly. The anchor regularization is actually reducing the TTT benefit slightly (from -0.0012 to -0.0007). The overall improvement is from getting lucky with more training steps (6976 vs 6915)."*
> — `agent_20260328_145932_8f257121.log`

**Result:** Best absolute val_bpb **1.1198** with 2-epoch TTT, but the TTT delta itself was capped at -0.0007 to -0.0012 regardless of configuration.

### Phase 6: Diminishing Returns (Mar 29) — $37.59 spent

#### The Ablation Misread

The agent had been operating under a critical misunderstanding — it believed SOTA's TTT delta was -0.0021, when the actual value was -0.0004:

> *"SOTA's TTT delta is only **-0.0004**, not -0.0021 as we assumed!"*
> *"Our TTT delta is **-0.0012** (3x better!)"*
> *"The real gap is in the base model: 1.1207 (ours) vs ~1.1198 (SOTA) = 0.0009 from BigramHash expansion"*
> — `agent_20260329_122049_ca65ff61.log`

This misread had led to over-investing in TTT tuning (5+ sessions) when the real gap was in the base model architecture (specifically, SOTA's larger BigramHash configuration that requires more training steps via Parameter Banking).

#### Catastrophic Experiments

- **Adam optimizer for TTT:** val_bpb 1.2620 (+0.14 regression). Adam's per-parameter learning rates are unreliable with very few gradient steps per chunk.
- **eval_seq_len=4096:** val_bpb 1.5502 (+0.43 regression). RoPE 4x extrapolation from train_seq=1024 fails completely.

#### Temperature Scaling: Confirming Calibration

> *"Temperature scaling does NOT help. T=1.0 is already optimal. Our model is well-calibrated."*
> — `agent_20260329_135739_18abbd82.log`

---

## What the Agent Does Well

### 1. Systematic Hyperparameter Characterization

The agent thoroughly maps out hyperparameter spaces rather than just finding one good value. Examples:
- QAT threshold: 0.0 (too little), 0.15 (optimal), 0.20 (too much)
- EMA decay: 0.997 (baseline), 0.998 (optimal), 0.999 (too broad)
- GPTQ clips: 5 (worse compression), 10 (optimal), 15 (no improvement)
- LeakyReLU slope: 0.0 (ReLU baseline), 0.5 (optimal), 0.7 (too symmetric)

### 2. Honest Self-Assessment

The agent frequently catches itself making incorrect attributions, as with the anchor regularization "new best" that was actually hardware variance (see Phase 5 above). It also correctly identifies when improvements come from noise vs. signal.

### 3. Detailed Post-Mortems

Every experiment gets a thorough analysis of why it succeeded or failed, with hypotheses about the underlying mechanisms. The experiment notes are genuinely useful for understanding the optimization landscape.

### 4. Budget Discipline

Despite running 79 evaluations, the agent stayed well within budget ($399.95 of $1,000) and consistently tracked spending. Cost per improvement point is reasonable given the competitive context.

### 5. Good Kill Decisions

The agent correctly abandoned SwiGLU locally without wasting a RunPod run, and stopped chasing LeakyReLU slope tuning after one confirming experiment.

---

## What the Agent Does Poorly

### 1. Local Tests Are Systematically Misleading

This is the most consistent failure pattern. Multiple techniques looked promising locally but regressed at scale:

| Technique | Local Signal | RunPod Result |
|-----------|-------------|---------------|
| Depth recurrence | 3.71 vs 4.41 BPB (strong win) | +0.035 regression |
| EMA+SWA blend | alpha=0.5 "significantly better" | No improvement |
| Grad clip 1.0 | 3.64 vs 3.74 BPB (clear win) | +0.0007 regression |

The root cause: 1-GPU, 90-second tests have fundamentally different dynamics than 8-GPU, 600-second training. DDP gradient averaging, full convergence behavior, and capacity-limited regimes only manifest at scale.

**The agent acknowledges this pattern but never develops a systematic mitigation** — e.g., discounting local wins below a threshold, or running longer local tests for architectural changes.

### 2. Repeated Rule Violations

The "one experiment per session" rule was violated in at least 5 sessions despite explicit human feedback. The agent's reasoning was usually pragmatic (the first experiment finished quickly, there was time), but the pattern shows difficulty following procedural constraints even when explicitly instructed.

### 3. Misreading Competitor Ablations

The critical misread of SOTA's TTT delta (-0.0021 vs actual -0.0004) led to ~5 sessions of over-investment in TTT tuning. The agent should have verified the ablation table more carefully when the number was central to its strategy.

### 4. Novel Ideas Mostly Fail

The agent's own creative ideas consistently regressed:
- Depth recurrence: +0.035
- Int5 quantization: +0.019
- MTP auxiliary loss: +0.011
- Label smoothing: +0.021
- Batch size reduction: +0.003
- Adam TTT: +0.14

The two biggest improvements came from:
1. **Brotli compression** — a straightforward engineering improvement
2. **LeakyReLU(0.5)²** — copied from a competitor's leaderboard entry

This suggests the agent is better at systematic evaluation and combination of known techniques than at generating novel architectural insights.

### 5. Slow to Pivot on Compression

The agent spent ~$90 trying to make QAT fit under 16MB with zstd when switching to brotli (which saved 645KB) would have solved the problem immediately. The compression alternative wasn't explored until the next day.

---

## Key Technical Insights

### What Works at 16MB Scale

1. **LeakyReLU(0.5)²** — Preserving negative gradient flow through the MLP is worth -0.0019 BPB. The squared activation creates beneficial asymmetry; slope 0.5 is the sweet spot.

2. **Brotli-10 compression** — Saves ~645KB over zstd-22 on quantized model weights. Key enabler for fitting EMA 0.998 models.

3. **EMA decay 0.998** — Broader averaging window improves generalization. Only viable with brotli compression.

4. **Conservative TTT** — SGD at lr=0.0005, 1-2 epochs gives a reliable -0.0007 to -0.0012 BPB improvement. Higher LR or more epochs cause catastrophic forgetting.

5. **GPTQ-lite with 10 clips** — Better quantization at zero training cost. 10 clips is the sweet spot (better compression than 5, same quality as 15).

6. **Legacy torch.save format** — `_use_new_zipfile_serialization=False` compresses better, saving ~645KB.

### What Doesn't Work at 16MB Scale

1. **Auxiliary training objectives** (MTP, label smoothing) — The model is too small; every gradient must focus on next-token prediction.

2. **Weight sharing / depth recurrence** — Capacity loss > training speed gain at this parameter count.

3. **Aggressive quantization** (int5) — 31 levels vs 63 levels is too coarse for MLP weights.

4. **Adam for TTT** — Per-parameter adaptive LR is unreliable with very few gradient steps.

5. **Eval context > 2x train context** — RoPE extrapolation fails beyond 2x (train=1024, eval=2048 OK, eval=4096 catastrophic).

### The Remaining Gap to SOTA

The gap is now **0.0004 BPB** (1.1198 vs 1.1194). Based on the agent's corrected ablation analysis:

- **SOTA's BigramHash:** 1536 buckets @ 512d (full model dim) vs agent's 2048 @ 128d. This accounts for ~0.0009 BPB.
- **SOTA's Parameter Banking:** Enables 83.3ms/step (vs 86ms), giving ~200 more training steps. This is what allows the larger BigramHash to converge.
- **Agent's TTT advantage:** -0.0012 delta vs SOTA's -0.0004. The agent is actually better at TTT.

The critical missing piece is **Parameter Banking** — a speed optimization that would unlock both more training steps and larger BigramHash configurations.

---

## Budget Efficiency

| Period | Runs | Spent | Improvements Found | Cost per Improvement |
|--------|------|-------|--------------------|---------------------|
| Mar 24 (infra) | 12 | $57.22 | 1 (baseline established) | $57.22 |
| Mar 25 (rapid) | 20 | $91.69 | 1 (code cleanup) | $91.69 |
| Mar 26 (compression) | 10 | $59.28 | 1 (brotli + EMA 0.998) | $59.28 |
| Mar 27 (architecture) | 9 | $67.99 | 1 (LeakyReLU) | $67.99 |
| Mar 28 (TTT) | 8 | $62.41 | 1 (TTT working) | $62.41 |
| Mar 29 (diminishing) | 4 | $37.59 | 0 | — |

**Failure rate:** ~75% of runs regressed or failed. This is typical for ML research at the frontier, but the agent could likely improve this by being more selective about what goes to RunPod.

**Wasted spend:**
- ~$20 on RunPod pods that never became SSH-ready (infrastructure)
- ~$90 on QAT artifact-size iterations (solved by brotli the next day)
- ~$35 on TTT over-tuning (based on misread ablation)
- ~$9 on foreseeable failures (Adam TTT, eval_seq 4096)

---

## Recommendations for Future Sessions

1. **Implement Parameter Banking** — This is the clear next step. It unlocks more training steps and larger BigramHash, addressing the remaining 0.0004 BPB gap.

2. **Develop better local test heuristics** — Require local wins to exceed a threshold (e.g., >2% relative improvement) before going to RunPod, or run longer local tests for architectural changes.

3. **Verify ablation numbers before strategic planning** — The TTT misread was costly. Double-check any competitor number that drives strategy.

4. **Explore orthogonal directions** — Vocabulary optimization, novel tokenizers, and cross-layer KV sharing haven't been tried and could provide independent improvements.

5. **Consider multi-seed validation** — With improvements now in the 0.0002-0.001 range, hardware variance is a significant confounder. Running 2-3 seeds would improve confidence in results.
