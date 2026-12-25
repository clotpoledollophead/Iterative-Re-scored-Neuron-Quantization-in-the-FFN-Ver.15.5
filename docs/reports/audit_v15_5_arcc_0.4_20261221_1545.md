# STRIPv15.5 implementation audit

Audit run: `audit_v15_5_arcc_0.4_20261221_1545` · 2026-12-21 15:45–17:07 · GPU 0 (A100 80 GB) · Qwen/Qwen3-4B · 1-bit

## Summary

The audit found no implementation defect. The code matches `version_record/ver15.5.md` on every point that was checked. Every hard invariant held on the real model:
- original-state equivalence with V15.1;
- uniform per-layer counts;
- nested masks;
- exact byte accounting;
- the scheduled saving window;
- gated-activation ordering;
- determinism.

The two substantive findings concern the method, not the code:

1. **The `direct` (answer-gradient projection) term has no effect, before or after quantization.** It contributes about 0.01% of the score. Removing it leaves the selected set unchanged (Jaccard ≥ 0.998 in every round). The refreshed gradient therefore affects selection only through the DEU relevance weights of the `spectral` term.
2. **The refresh does change which neurons are selected.** The overall ranking barely moves (Spearman ≥ 0.97 against the static original-teacher ranking). However, the neurons added in each round increasingly differ from what a static ranking would add: Jaccard falls from 0.81 in round 2 to 0.30 in round 8. By round 8 the cumulative mask shares 82% with the static mask.

## Scope and method

| Item | Setting |
|---|---|
| Code audited | `run_stripv15_5.py`, `methods/stripv15_5/*`, and the V15.1/V15.2/V15 helpers they call. Source: `FengZhiQuan1046/STRIP_2026` at commit `06e2f35`. |
| Static review | Code read against every section of `ver15.5.md` |
| Unit tests | `tests/test_stripv15_5.py` and `tests/test_stripv15_1.py`, CPU and CUDA (`RUN_V155_CUDA_TEST=1`). The `tests/test_stripv15_1_binary.py` checks were also run; that file has since been removed from this trimmed V15.5-only tree. Results are in the Unit tests section below. |
| Real-model audit | `scripts/audit_v15_5.py`. It calls the method's own functions unchanged and adds independent reference computations. |
| Calibration | ARC-C, seed 0, 64,000 tokens. 1,380 fit options and 64 selection options. |
| Schedule | Final saving 0.4 with 32 rounds, as in V15.5. The first 8 rounds were executed, reaching a whole-model saving of 0.10. |
| Environment | `~/venvs/prune_gisp`: torch 2.4.1, transformers 4.53.2. Triton packed kernels. |

The audit does not modify any method code. Raw results are in `logs/audit/stripv15_5/audit_v15_5_arcc_0.4_20261221_1545/` (`audit.jsonl`, `A_original_equivalence.json`, `B_rounds.json`, `C_gated_order.json`, `D_packed_gradient.json`).

## Unit tests

All 11 tests passed, including the two CUDA tests on GPU 0. These tests use a 2-layer toy Qwen3 (hidden 32, intermediate 128). The real-model checks below cover what they cannot.

The venv contains an unrelated `tests` package in `site-packages` that shadows the repository's `tests/` namespace package. As a result, `python -m unittest tests.test_stripv15_5` fails with `ModuleNotFoundError`. The tests were run through a small loader that maps `tests` to the repository directory; no repository file was changed. Adding `tests/__init__.py`, or removing the stray package, would fix the documented command.

## Static review against the specification

| Spec section | Requirement | Finding |
|---|---|---|
| §2 | Gate row, Up row and Down column quantized together; BF16 and low-bit branches added; rebuilt from original master weights | Matches. `MixedMLP151` is rebuilt from `originals[i]` with the complete sorted membership (`runtime.py` `compress`). |
| §2 | 1-bit format: mean-absolute padded-group scale, zero → positive, 8 codes per byte; INT32 indices | Matches (`core/lowbit.py`, `MixedMLP151.selected_indices`). |
| §3 | V15.1 calibration, fit/selection split and single answer position reused | Matches (`methods/stripv15_5/data.py` wraps V15.1 `prepare`/`positions`). |
| §4 | Current likelihoods → coefficients (gold 1, alternatives −softmax) → second forward/backward; frozen parameters | Matches (`scoring.py` `current_statistics`). |
| §5 | Packed input-gradient wrapper; native forward unchanged; restored in `finally` | Matches (`autograd.py`). |
| §6 | Fixed original-Down SVD basis; relevance from current gated activations reassembled in original order; gradient at the summed MLP output | Matches; ordering verified numerically in check C. |
| §7 | Unchanged V15.1 `channel_scores` on current inputs | Matches (`rescore` calls `methods/stripv15_1/deu.channel_scores`). |
| §8 | Common count; exact byte table with padding and indices; smallest feasible count ≥ previous; header reserve; τ = 0.005 | Matches (`select_increment`). |
| §9 | Rank still-BF16 neurons by score, ties broken by index; nested masks; byte verification | Matches (`np.lexsort((eligible, values))`; runtime assertions). |
| §10 | KL is diagnostic only | Matches; KL never gates a round. |
| §11 | Latest-round checkpoint, fingerprint and membership-hash checks on resume; final reload verified with `atol=0` | Matches. Not exercised on the real model here (see Not covered). |

## Real-model checks

### A. Original-state equivalence with V15.1 — pass

On the unmodified BF16 model, V15.5's `current_statistics` and V15.1's `teacher_statistics` gave bitwise-identical gradients and relevance in all 36 layers. The maximum difference was 0.0. Each measurement took 228 s (V15.5) and 226 s (V15.1).

### B. Eight executed rounds of the 0.4 schedule — every invariant held

| Round | Count / layer | Saving | Bytes = scan | Nested | Uniform | KL | Jaccard, added vs static | Jaccard, cumulative vs static (min layer) | Spearman vs static |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 205 | 0.0127 | yes | yes | yes | 0.040 | 1.000 | 1.000 (1.000) | 1.000 |
| 2 | 406 | 0.0252 | yes | yes | yes | 0.072 | 0.805 | 0.898 (0.850) | 0.997 |
| 3 | 606 | 0.0377 | yes | yes | yes | 0.292 | 0.663 | 0.871 (0.804) | 0.995 |
| 4 | 806 | 0.0501 | yes | yes | yes | 0.297 | 0.542 | 0.854 (0.785) | 0.991 |
| 5 | 1007 | 0.0627 | yes | yes | yes | 0.150 | 0.448 | 0.837 (0.762) | 0.987 |
| 6 | 1207 | 0.0751 | yes | yes | yes | 0.255 | 0.383 | 0.826 (0.740) | 0.983 |
| 7 | 1408 | 0.0877 | yes | yes | yes | 0.337 | 0.340 | 0.819 (0.748) | 0.979 |
| 8 | 1610 | 0.1001 | yes | yes | yes | 0.735 | 0.301 | 0.816 (0.741) | 0.974 |

Every round's actual saving fell inside the scheduled window [ρ_t, ρ_t + 0.005].

![Per-round selection overlap and KL](figures/audit_v15_5_arcc_0.4_20261221_1545/rounds.png)

"Static" means the lowest-scoring neurons under the round-1 scores, which are the original-model scores and are never refreshed. Round 1 equals static by construction. The divergence from round 2 onward shows that the refresh changes which neurons are chosen. The changes are concentrated near each round's selection threshold rather than across the whole ranking.

The teacher-choice KL is not monotone (0.297 → 0.150 → 0.735). The specification treats KL as a diagnostic and does not claim monotonicity, so this is not a defect.

**Score composition.** The table shows the mean share of each term across still-BF16 candidates and layers.

| Round | base | λ·d·spectral | μ·direct | Jaccard of added set without `direct` | Jaccard of added set using `base` only |
|---|---|---|---|---|---|
| 1 | 0.202 | 0.798 | 0.00012 | 0.9997 | 0.376 |
| 4 | 0.201 | 0.799 | 0.00011 | 0.9997 | 0.132 |
| 8 | 0.198 | 0.801 | 0.00011 | 0.9984 | 0.098 |

The `direct` term is the gradient projection normalized by ‖g‖². It measures only one of 2,560 output directions, and unlike `spectral` it is not rescaled by the hidden width, so it stays about 1/2,500 of `base`. After quantization the current-student gradient still enters the ranking almost entirely through the relevance weights in `spectral`. Selection is driven by `spectral`: `base` alone would pick a largely different set.

### C. Gated-activation capture order in mixed MLPs — pass

For layers 0, 5, …, 35 in the round-8 mixed state, relevance was recomputed from gated activations rebuilt explicitly in original neuron order (BF16 branch at the BF16 indices, 1-bit branch at the selected indices).
- The recorded relevance matched with relative error 0.9e-4 to 2.6e-4, which is floating-point rounding.
- Control: deliberately using the concatenated `[BF16, 1-bit]` order gives errors of 0.37 to 0.76.

### D. Packed-branch gradients against a dequantized reference — consistent; not an isolated test of the backward

In the round-8 state, every `PackedLowBitLinear` was temporarily replaced by a BF16 linear holding its dequantized weight, and the measurement was repeated.
- Gradients agree in direction: cosine ≥ 0.996 in every layer.
- Relevance differs by at most 0.9%.
- Gradient magnitudes differ by 7–9% relative.

The two runs do not share a forward pass. The Triton packed kernel and a BF16 matmul over dequantized weights give fit-option log-likelihoods that differ by up to 1.12 nats, so their activations differ too. This check therefore cannot separate a backward error from that forward difference. Exact backward correctness of the wrapper on a single layer is established by the CUDA unit test, which matches bitwise.

The size of the forward difference between the two 1-bit execution paths is informational. The specification requires the native packed forward, which is what the method uses.

### E. Determinism — pass

Repeating the current-state measurement in the same packed state gave:
- identical gradient SHA-256 in all layers;
- identical likelihoods (difference 0.0);
- bitwise-identical scores;
- an identical KL.

The exact-equality checks used on resume and reload are therefore achievable on this hardware and software stack.

## Cost

| Step | Time |
|---|---|
| Round 1 scoring (BF16 model) | 225 s |
| Rounds 2–8 scoring (gradients pass through packed branches) | 307–347 s |
| Projected compression time per target (32 rounds) | about 3 h, before evaluation |
| Projected full campaign (8 tasks × 4 savings) | about 4 days of compression alone, plus about 40 min of evaluation per model |

## Not covered

- **Resume on the real model.** Interrupting and resuming from `latest_round.pt` was not exercised. The toy-model unit test covers it, and check E shows the determinism it relies on.
- **Rounds 9–32 and the final checkpoint, reload and evaluation path.** These were not exercised in this audit. The upstream run `v15_5_1bit_qwen3_4b_gpu0_20261221_014552` completed all four ARC-C targets and logged `packed_checkpoint_reload_verified` and `checkpoint_integrity_verified` for each.
- **Other calibration tasks and the 2-bit control.**

## Recommendations

1. Decide whether `direct` should matter. If the answer gradient is meant to influence selection, μ needs to be on the order of the hidden width (about 2,560), matching the λ·d scaling of `spectral`. Otherwise the term can be documented as inert.
2. Run the one-round control (`--rounds 1`) and the 32-round method at matched bytes before attributing any accuracy difference to the refresh. Check B shows that the two select measurably different sets.
3. Fix the test-runner shadowing, either with `tests/__init__.py` or by removing the stray `site-packages/tests`, so that the documented `python -m unittest tests.test_stripv15_5` command works.
