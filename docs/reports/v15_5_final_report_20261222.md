# Iterative Re-scored Neuron Quantization (STRIP v15.5) on Qwen3-4B

All 32 models finished (2026-12-25).

## 1. Introduction

Serving a large language model is mainly a memory problem. Each generated token requires reading every weight, so the checkpoint size decides which devices can host the model and how fast it responds. In Qwen3-4B, about two-thirds of the parameters sit in the MLP blocks, which makes them the natural target for compression.

Quantizing every weight to one or two bits usually breaks the model, because the weights are not equally important. A few channels carry large activations or task-critical features, and errors there spread through every later layer. Many others tolerate a crude approximation. Mixed precision exploits this difference: it keeps the sensitive parts in BF16 and pushes the rest to 1 bit, reaching the same saving with far less damage. We choose precision per MLP *neuron*, meaning row *j* of `gate_proj`, row *j* of `up_proj` and column *j* of `down_proj`. A neuron is a natural functional unit, and treating it as a whole keeps the storage format structured.

The hard question is which neurons to quantize. Our earlier method, STRIP v15.1, scored neurons once on the original model, but that ranking goes stale once thousands of neurons have been quantized. v15.5, *Iterative Re-scored Neuron Quantization* (IRNQ), instead compresses gradually and re-scores the current model at every step.

## 2. Methodology

Quantized weights keep only their sign, plus one scale (mean |w|) per group of 64. For neuron $j$ with activation $z_j = \sigma(w^{g}_j x)\,(w^{u}_j x)$ and `down_proj` column $d_j$, hats denote the 1-bit versions. Its score is

$$
s_j = \underbrace{\mathbb{E}_x\big\|z_j d_j - \hat z_j \hat d_j\big\|^2}_{\text{output error}}
+ \lambda H \underbrace{\sum_{r=1}^{128} \bar\rho_r\, \mathbb{E}_x\big(z_j u_r^\top d_j - \hat z_j u_r^\top \hat d_j\big)^2}_{\text{task-relevant SVD directions}}
+ \mu \underbrace{\mathbb{E}_x \frac{\big(z_j g^\top d_j - \hat z_j g^\top \hat d_j\big)^2}{\|g\|^2}}_{\text{answer gradient}}
$$

where $u_r$ are the top left singular vectors of `down_proj`, $\bar\rho_r$ their normalized task relevance ($\sum_r \bar\rho_r = 1$), $g$ the gradient of the answer margin with respect to the MLP output, $H = 2560$ the hidden size, and $\lambda = \mu = 1$. Lower scores mean safer to quantize.

The whole-model saving target ρ is reached over 32 rounds on a linear schedule. In each round, IRNQ runs the current mixed model on calibration data and recomputes gradients and scores. It then picks the per-layer count whose exact serialized size meets the round's target, and quantizes the lowest-scoring BF16 neurons in every layer. Quantized neurons are never restored, and no weights are retrained.

Each model is calibrated on 64k tokens from one task, at savings of 0.2, 0.3, 0.4 or 0.5. Every model is evaluated zero-shot on 8 tasks with lm-eval-harness, giving 32 models in total.

## 3. Results

An audit of every round of all 32 models found no deviation from the specification.

**Table 1.** Accuracy of the model calibrated on ARC-C, evaluated on all 8 tasks, and final KL to the original model's answers. The BF16 row is the unmodified model under the same evaluation.

| Saving | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | WinoGrande | KL |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 0.504 | 0.803 | 0.850 | 0.522 | 0.298 | 0.752 | 0.501 | 0.663 | 0 |
| 0.2 | 0.461 | 0.766 | 0.798 | 0.421 | 0.276 | 0.713 | 0.426 | 0.611 | 1.00 |
| 0.3 | 0.409 | 0.706 | 0.710 | 0.340 | 0.238 | 0.664 | 0.371 | 0.554 | 1.41 |
| 0.4 | 0.182 | 0.290 | 0.387 | 0.260 | 0.126 | 0.532 | 0.333 | 0.496 | 2.77 |
| 0.5 | 0.206 | 0.253 | 0.378 | 0.258 | 0.138 | 0.516 | 0.334 | 0.500 | 4.04 |

**Table 2.** Accuracy of each model on its own calibration task.

| Saving | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | WinoGrande |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 0.461 | 0.761 | 0.800 | 0.470 | 0.288 | 0.736 | 0.473 | 0.632 |
| 0.3 | 0.409 | 0.702 | 0.609 | 0.399 | 0.250 | 0.695 | 0.429 | 0.595 |
| 0.4 | 0.182 | 0.279 | 0.515 | 0.261 | 0.120 | 0.551 | 0.342 | 0.505 |
| 0.5 | 0.206 | 0.248 | 0.378 | 0.260 | 0.132 | 0.511 | 0.337 | 0.500 |

**Table 3.** All models at 20% saving: rows are calibration tasks, columns are evaluation tasks. Below them, the BF16 model and the two GISP baselines on the same Qwen3-4B and evaluation; GISP calibrates once on a 7-task mix, and its 20% target is a decoder-parameter fraction, so it saves fewer bytes (pruning only zeroes weights).

| Calibrated on | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | WinoGrande | Mean | KL |
|---|---|---|---|---|---|---|---|---|---|---|
| ARC-C | **0.461** | 0.766 | 0.798 | 0.421 | 0.276 | 0.713 | 0.426 | 0.611 | 0.559 | 1.00 |
| ARC-E | 0.445 | **0.761** | 0.796 | 0.412 | 0.280 | 0.710 | 0.421 | 0.596 | 0.553 | 0.39 |
| BoolQ | 0.342 | 0.646 | **0.800** | 0.373 | 0.184 | 0.661 | 0.417 | 0.586 | 0.501 | 0.28 |
| HellaSwag | 0.324 | 0.638 | 0.788 | **0.470** | 0.232 | 0.729 | 0.432 | 0.630 | 0.530 | 0.99 |
| OBQA | 0.391 | 0.723 | 0.806 | 0.441 | **0.288** | 0.719 | 0.434 | 0.627 | 0.554 | 0.36 |
| PIQA | 0.400 | 0.732 | 0.812 | 0.454 | 0.286 | **0.736** | 0.446 | 0.601 | 0.558 | 0.22 |
| SIQA | 0.331 | 0.617 | 0.817 | 0.433 | 0.228 | 0.688 | **0.473** | 0.631 | 0.527 | 0.35 |
| WinoGrande | 0.342 | 0.635 | 0.812 | 0.459 | 0.254 | 0.711 | 0.430 | **0.632** | 0.534 | 0.43 |
| BF16 (original) | 0.504 | 0.803 | 0.850 | 0.522 | 0.298 | 0.752 | 0.501 | 0.663 | 0.612 | 0 |
| GISP pruning (20%, 0% bytes saved) | 0.396 | 0.693 | 0.825 | 0.406 | 0.230 | 0.688 | 0.444 | 0.627 | 0.538 | — |
| GISP 2-bit (20%, 15% bytes saved) | 0.369 | 0.642 | 0.747 | 0.359 | 0.214 | 0.676 | 0.421 | 0.561 | 0.499 | — |

At 20% saving, 33% of MLP neurons are 1-bit and every model remains usable. Calibrating on a task usually helps that task: HellaSwag, OBQA, PIQA, SIQA and WinoGrande all score higher on their own calibration than under ARC-C calibration (SIQA 0.473 against 0.426), while ARC-E and BoolQ are unchanged. The cost elsewhere depends strongly on the calibration set. BoolQ calibration drops OBQA to 0.184 and averages 0.50 over the 8 tasks, against 0.55–0.56 for ARC-C, ARC-E, OBQA and PIQA. The 1-bit sets differ accordingly: ARC-C and ARC-E share most of theirs (Jaccard 0.71), HellaSwag and WinoGrande 0.56, and BoolQ only 0.26–0.32 with the others.

Every calibration task collapses beyond 30% saving. At 30% the 8-task means are still 0.44–0.50, except BoolQ calibration at 0.39; at 40% all eight models fall to 0.33–0.34, and every 50% model is at chance, with several tasks below chance. An independent earlier run shows the same break point for ARC-C. The KL to the original model does not reliably warn of the collapse. For ARC-E at 40% it stays below 0.7 for 25 rounds and then climbs to 9.2. But BoolQ at 30% ends at only 0.52 while the transfer tasks are at chance, and WinoGrande stays at 0.53 and 0.61 at 40% and 50% although every task is at chance, because KL is measured only on the calibration task's own answer options.

The GISP baselines degrade gradually instead. Their 8-task means fall from 0.54 to 0.37 (pruning, which saves no bytes) and from 0.50 to 0.39 (2-bit, saving 15% to 38% of bytes). At 20% saving, the better-calibrated STRIP models match or beat both (0.55–0.56 for ARC-C, ARC-E, OBQA and PIQA calibration) while saving more bytes than GISP 2-bit. From 40% on, STRIP falls to about 0.33, below GISP 2-bit at 0.43 with 31% saved. Against the BF16 model (8-task mean 0.612), 20% saving with ARC-C calibration costs 0.05 in mean accuracy: 0.04 on ARC-C and ARC-E, 0.05 on BoolQ, 0.02 on OBQA and 0.08 on SIQA.

The answer-gradient term turns out to be inert. Projecting the error onto a single direction captures about 1/H of its energy (measured D/B median 3.89×10⁻⁴, against 1/2560 = 3.91×10⁻⁴), so with μ = 1 it contributes a median 0.012% of the score. Replaying all 1,079 saved rounds without it leaves 99.96% of the 1-bit selections unchanged (2,698 of 6,357,060 neurons, at most 10 per round). In practice the score is B + λH·S, with the SVD term making up about 80% of it.

Re-scoring clearly changes the selection: by round 25, the neurons added in a round overlap only about 0.1 (Jaccard) with what the round-1 ranking would choose. Yet at 20% saving a one-shot control reaches similar accuracy (ARC-C 0.446). Figure 1 shows what changes at the break point. Below it, the final-round ranking still explains the selection: only 1.5–3.5% of neurons ranked beyond k are 1-bit. At 40% it no longer does (37.5% for ARC-C, 38.1% for ARC-E), mostly in layers 5–33.

![](figures/v15_5_1bit_r32_qwen3_4b_gpu0_20261221_1803_audit/rank_profile_arcc.png)

**Fig. 1.** Left: share of 1-bit neurons by final-round score rank (dashed: perfect agreement). Right: per layer, the share of k explained by the final ranking.

## 4. Conclusion and future work

IRNQ works as specified and preserves a usable model at 20% whole-model saving, but every calibration task breaks between 30% and 40%. Re-scoring every round changes which neurons are chosen, but so far without a clear accuracy gain over one-shot selection, and the answer-gradient term has no effect at the chosen weight. The calibration task matters more than expected: it decides which abilities survive, not only how well the calibration task itself does.

The next steps follow from this. First, we will measure a full one-shot baseline. Second, we will rerun with μ ≈ H so that the answer gradient actually counts. Third, the recomputed scores should also set each layer's budget, since stability differs sharply across layers, and the method should be able to undo stale choices. Finally, the schedule should slow or stop on a held-out multi-task check rather than the calibration KL, which missed the BoolQ collapse.

## Appendix. Full results

**Table A1.** Zero-shot accuracy (`acc`) of all 32 models: rows are calibration task and saving, columns are evaluation tasks; bold marks the calibration task. KL is the final KL to the original model on the calibration task. Results with `acc_norm` are in `figures/v15_5_results_table.png`.

| Saving | Calibrated on | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | WinoGrande | Mean | KL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | ARC-C | **0.461** | 0.766 | 0.798 | 0.421 | 0.276 | 0.713 | 0.426 | 0.611 | 0.559 | 1.00 |
| 0.2 | ARC-E | 0.445 | **0.761** | 0.796 | 0.412 | 0.280 | 0.710 | 0.421 | 0.596 | 0.553 | 0.39 |
| 0.2 | BoolQ | 0.342 | 0.646 | **0.800** | 0.373 | 0.184 | 0.661 | 0.417 | 0.586 | 0.501 | 0.28 |
| 0.2 | HellaSwag | 0.324 | 0.638 | 0.788 | **0.470** | 0.232 | 0.729 | 0.432 | 0.630 | 0.530 | 0.99 |
| 0.2 | OBQA | 0.391 | 0.723 | 0.806 | 0.441 | **0.288** | 0.719 | 0.434 | 0.627 | 0.554 | 0.36 |
| 0.2 | PIQA | 0.400 | 0.732 | 0.812 | 0.454 | 0.286 | **0.736** | 0.446 | 0.601 | 0.558 | 0.22 |
| 0.2 | SIQA | 0.331 | 0.617 | 0.817 | 0.433 | 0.228 | 0.688 | **0.473** | 0.631 | 0.527 | 0.35 |
| 0.2 | WinoGrande | 0.342 | 0.635 | 0.812 | 0.459 | 0.254 | 0.711 | 0.430 | **0.632** | 0.534 | 0.43 |
| 0.3 | ARC-C | **0.409** | 0.706 | 0.710 | 0.340 | 0.238 | 0.664 | 0.371 | 0.554 | 0.499 | 1.41 |
| 0.3 | ARC-E | 0.392 | **0.702** | 0.690 | 0.328 | 0.236 | 0.651 | 0.360 | 0.545 | 0.488 | 0.60 |
| 0.3 | BoolQ | 0.206 | 0.418 | **0.609** | 0.275 | 0.138 | 0.567 | 0.350 | 0.521 | 0.386 | 0.52 |
| 0.3 | HellaSwag | 0.259 | 0.504 | 0.716 | **0.399** | 0.222 | 0.678 | 0.395 | 0.588 | 0.470 | 6.86 |
| 0.3 | OBQA | 0.334 | 0.628 | 0.695 | 0.354 | **0.250** | 0.651 | 0.375 | 0.561 | 0.481 | 0.63 |
| 0.3 | PIQA | 0.289 | 0.590 | 0.680 | 0.376 | 0.220 | **0.695** | 0.376 | 0.552 | 0.472 | 0.68 |
| 0.3 | SIQA | 0.244 | 0.473 | 0.694 | 0.344 | 0.152 | 0.628 | **0.429** | 0.565 | 0.441 | 0.68 |
| 0.3 | WinoGrande | 0.265 | 0.468 | 0.605 | 0.380 | 0.206 | 0.657 | 0.398 | **0.595** | 0.447 | 0.50 |
| 0.4 | ARC-C | **0.182** | 0.290 | 0.387 | 0.260 | 0.126 | 0.532 | 0.333 | 0.496 | 0.326 | 2.77 |
| 0.4 | ARC-E | 0.188 | **0.279** | 0.383 | 0.259 | 0.130 | 0.536 | 0.334 | 0.490 | 0.325 | 9.22 |
| 0.4 | BoolQ | 0.203 | 0.271 | **0.515** | 0.260 | 0.140 | 0.536 | 0.335 | 0.478 | 0.342 | 0.58 |
| 0.4 | HellaSwag | 0.189 | 0.288 | 0.424 | **0.261** | 0.120 | 0.534 | 0.335 | 0.495 | 0.331 | 25.11 |
| 0.4 | OBQA | 0.187 | 0.297 | 0.401 | 0.262 | **0.120** | 0.530 | 0.333 | 0.506 | 0.329 | 3.01 |
| 0.4 | PIQA | 0.192 | 0.285 | 0.390 | 0.262 | 0.126 | **0.551** | 0.336 | 0.504 | 0.331 | 2.16 |
| 0.4 | SIQA | 0.195 | 0.287 | 0.392 | 0.263 | 0.126 | 0.538 | **0.342** | 0.498 | 0.330 | 5.18 |
| 0.4 | WinoGrande | 0.199 | 0.283 | 0.444 | 0.261 | 0.118 | 0.539 | 0.342 | **0.505** | 0.336 | 0.53 |
| 0.5 | ARC-C | **0.206** | 0.253 | 0.378 | 0.258 | 0.138 | 0.516 | 0.334 | 0.500 | 0.323 | 4.04 |
| 0.5 | ARC-E | 0.212 | **0.248** | 0.378 | 0.259 | 0.128 | 0.524 | 0.335 | 0.503 | 0.323 | 9.49 |
| 0.5 | BoolQ | 0.218 | 0.247 | **0.378** | 0.256 | 0.122 | 0.521 | 0.344 | 0.494 | 0.323 | 2.04 |
| 0.5 | HellaSwag | 0.218 | 0.253 | 0.400 | **0.260** | 0.132 | 0.524 | 0.334 | 0.504 | 0.328 | 39.00 |
| 0.5 | OBQA | 0.215 | 0.247 | 0.378 | 0.259 | **0.132** | 0.528 | 0.341 | 0.496 | 0.325 | 5.06 |
| 0.5 | PIQA | 0.209 | 0.249 | 0.378 | 0.260 | 0.128 | **0.511** | 0.335 | 0.498 | 0.321 | 3.92 |
| 0.5 | SIQA | 0.207 | 0.251 | 0.379 | 0.260 | 0.132 | 0.524 | **0.337** | 0.492 | 0.323 | 6.84 |
| 0.5 | WinoGrande | 0.213 | 0.248 | 0.378 | 0.259 | 0.126 | 0.522 | 0.340 | **0.500** | 0.323 | 0.61 |
| — | BF16 (original) | 0.504 | 0.803 | 0.850 | 0.522 | 0.298 | 0.752 | 0.501 | 0.663 | 0.612 | 0 |
