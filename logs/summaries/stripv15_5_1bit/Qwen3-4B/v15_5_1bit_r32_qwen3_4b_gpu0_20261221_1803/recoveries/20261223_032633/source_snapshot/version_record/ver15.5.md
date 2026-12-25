# STRIPv15.5: Current-Model Importance Refresh with Uniform Layer Compression

## 1. Status and scope

V15.5 is implemented and functionally tested. No completed pretrained V15.5 accuracy result is claimed. The default backbone is `Qwen/Qwen3-4B`, with 1-bit MLP weights and a matched 2-bit control. Creating this version does not stop existing tmux experiments or launch a new campaign.

Keep the approximately average layer-allocation principle of V15.1. V15.5 uses one common integer selected-neuron count across all equal-width Qwen3-4B MLPs at each scheduled target. Importance determines which neurons within each layer are quantized, not how many channels that layer receives. V15.1 can differ by a few channels because of its local budget rounding; compare actual deployed bytes explicitly.

The intended change is repeated importance estimation on the current assembled student. Each iteration recomputes complete fit-option likelihoods, task-margin coefficients, sampled MLP inputs, current gated activations, activation gradients through the whole current model, and DEU relevance. Apply the unchanged V15.1 channel-score formula to these refreshed measurements. Scores from the original teacher are not reused after the model changes.

There are no soft lower/upper bounds, soft penalties, cross-layer budget transfers, layer-protection heuristics, scale fitting, or previous-version membership initialization. The default schedule has 32 rounds. KL against the original teacher is a diagnostic, not a gate that can stop the schedule before its requested final saving.

## 2. Deployment and binary format

Every original neuron remains present. Selecting neuron $j$ quantizes its Gate row, Up row, and matching Down column together. Attention weights, embeddings, LM head, normalization weights, residual width, and activations retain their original BF16 execution form. Preserve native runtime-buffer precision, including FP32 RoPE frequencies.

$$
z_{\ell j}(h)=\operatorname{SiLU}((G_\ell h)_j)(U_\ell h)_j,\qquad M_\ell(h)=D_\ell z_\ell(h).
$$

- $\ell$: Decoder-layer index, zero-based.
- $j$: Original intermediate-neuron index.
- $h$: Normalized MLP input for one token.
- $G_\ell,U_\ell$: Original Gate and Up weight matrices.
- $D_\ell$: Original Down matrix.
- $z_\ell$: Gated intermediate activation vector.
- $M_\ell$: Original bias-free MLP mapping.

Split each MLP into BF16 and low-bit branches using sorted original indices and add their outputs. Rebuild changed branches from original BF16 master weights; never quantize already-quantized weights again. The master weights are calibration-side data and are not part of the deployed student.

Use input-axis groups of 64 weights, zero padding, and one FP32 scale per group. Binary codes reconstruct negative or positive mean-absolute padded-group scale; zero gets the positive sign. Pack eight codes per byte. The 2-bit control uses scale max-absolute-value divided by three, four levels negative three/negative one/positive one/positive three times scale, thresholds negative twice scale/zero/positive twice scale, and four codes per byte. All-zero groups reconstruct zero. Selected-index buffers are INT32.

## 3. Preserve V15.1 calibration and score sampling

Use ARC-C, ARC-E, BoolQ, HellaSwag, OBQA, PIQA, SIQA, and Winogrande, independently conditioned on each dataset. Use seed 0 and up to 64,000 training-side calibration input tokens per dataset, counting all options. Use established zero-shot task formatting, answer-preserving truncation, and maximum sequence length 512.

Split complete questions into fit and selection roles before computing importance: three of every four training questions fit, and the remaining questions form a selection pool. Use the complete final question as fallback for small sets and require nonempty disjoint roles. The selection set contains complete groups fitting a 64-option-sequence cap. Unused selection-pool questions never enter fit.

Preserve V15.1's single deterministic answer-prediction position per fit option. If there are several supervised answer tokens, choose the same position using the existing example-index rule. Use that position at every layer and every round. The loss still sums all supervised continuation tokens and uses complete option groups. The sampled position only limits stored activation/gradient features. Do not substitute the eight-position V15.2/V15.3 protocol.

Record training indices, option metadata and gold indices, token/label tensors or hashes, split/position rules, task-definition hashes, model revision, random seed, and source fingerprints. Official evaluation data never determine importance or membership.

## 4. Current-student task objective and gradients

Let $Q^{(t-1)}$ denote the actual packed student before round $t$, including every earlier quantization decision. Compute all fit-option continuation loglikelihoods using this model:

$$
v_t(c\mid x)=\sum_{p\in\mathcal T_{x,c}^{\mathrm{ans}}}\log P_{Q^{(t-1)}}(s_{x,c,p}\mid s_{x,c,<p}),\qquad \mathcal M_t(x)=v_t(c^*(x)\mid x)-\log\sum_{c\ne c^*(x)}\exp v_t(c\mid x).
$$

- $t$: Quantization-round index.
- $x$: A complete training-side fit question.
- $c$: An answer-option index in that question's option set.
- $c^*(x)$: Its gold option.
- $s_{x,c,p}$: Token at position $p$ in the question-plus-option sequence.
- $\mathcal T_{x,c}^{\mathrm{ans}}$: Supervised continuation-token positions.
- $P_{Q^{(t-1)}}$: Current assembled student's token distribution.
- $v_t$: Complete continuation loglikelihood, without length normalization.
- $\mathcal M_t$: Gold-versus-alternatives margin, preserving the V15.1 derivative convention.

Recompute alternative-option coefficients from those current likelihoods. The gold coefficient is 1 and each alternative coefficient is the negative softmax over alternatives. Treat coefficients as constants when differentiating each option's likelihood; summing these derivatives gives the complete-question margin gradient at the current model.

$$
g_{\ell,c}^{(t)}(x)=\left.\frac{\partial\mathcal M_t(x)}{\partial y_{\ell,c,p(x,c)}(x)}\right|_{Q^{(t-1)}}.
$$

- $p(x,c)$: Fixed V15.1 sampled prediction position for this option.
- $y_{\ell,c,p}$: Current MLP's full output before its residual addition, including both precision branches.
- $g_{\ell,c}^{(t)}$: Current-model output gradient at that sampled position.

Freeze all model parameters and scale buffers. Backward computes activation derivatives, not parameter updates. A first forward pass obtains current complete-option likelihoods; a second forward/backward pass with current coefficients records inputs, gated activations and gradients. No cached original-teacher gradients enter this measurement.

## 5. Backward through frozen packed branches

Native packed linears have a fused inference forward without an existing autograd rule. During current-state measurement only, install a version-local input-gradient wrapper around each frozen packed linear:

$$
Y=X\widehat W^T,\qquad \frac{\partial\mathcal M}{\partial X}=\frac{\partial\mathcal M}{\partial Y}\widehat W.
$$

- $X,Y$: Row-batched input and output activations.
- $\widehat W$: Weight reconstructed from that module's current packed codes and FP32 scales at execution dtype.
- The derivatives are with respect to input activations; codes, scales and model weights receive no updates.

The wrapper calls the unchanged native packed forward. During backward, reconstruct only the current linear's matrix to compute the input derivative, then release the temporary matrix. Do not retain all dequantized MLP matrices across the full model forward. No straight-through estimator for sign decisions is needed because discrete weights are constants and are not optimized.

Restore every module's original forward method in a `finally` block, including on exceptions. Remove calibration hooks after every measurement. CPU and CUDA checks must establish unchanged forward values, correct input gradients against a dequantized reference, and unchanged packed/scaled weights.

## 6. Refresh DEU relevance while retaining its analysis basis

Construct original-Down rank-128 analysis factors using FP32 randomized SVD, up to 16 oversampling directions, two power iterations, and seed 0. The original reference factors remain fixed across rounds, matching their V15.1 analysis role:

$$
D_\ell\approx U_\ell^{\mathrm{svd}}\Sigma_\ell(V_\ell^{\mathrm{svd}})^T,\qquad a_{\ell i}^{(t)}=\frac{1}{N_F}\sum_{(x,c)\in\mathcal O_F}\left|\sigma_{\ell i}\bigl(v_{\ell i}^T z_{\ell,c,p(x,c)}^{(t)}\bigr)\bigl(u_{\ell i}^T g_{\ell,c}^{(t)}\bigr)\right|.
$$

- $U_\ell^{\mathrm{svd}},\Sigma_\ell,V_\ell^{\mathrm{svd}}$: Original Down reference SVD factors; these are distinct from the Up weight $U_\ell$.
- $i$: Retained reference-DEU direction index.
- $\sigma_{\ell i},u_{\ell i},v_{\ell i}$: Original reference singular value and left/right vectors.
- $\mathcal O_F$: Complete fit-option sequences.
- $N_F=|\mathcal O_F|$: Number of fit options; relevance uses V15.1's uniform option weighting.
- $z^{(t)}$: Current gated activations, not original-teacher activations.
- $a_{\ell i}^{(t)}$: Fresh relevance of a reference DEU under the current student.

For mixed MLPs, capture inputs to both BF16 and low-bit Down branches and reconstruct the activation vector in original neuron order. This includes current low-bit Gate/Up outputs. Capture gradients at the summed MLP output. A reference basis is retained for consistency and cost; the method does not claim to recompute the SVD of the current effective Down matrix. Activations, gradients, option coefficients, relevance and candidate scores are refreshed each round.

## 7. Preserve the V15.1 neuron-score formula

For a still-BF16 candidate neuron, evaluate its BF16 and proposed low-bit contributions on the current sampled MLP inputs. The proposal quantizer uses the same format and full-original-order Down grouping proxy as V15.1:

$$
\delta y_{\ell j}^{(t)}(h)=D_\ell[:,j]z_{\ell j}^{\mathrm{BF16}}(h)-\widehat D_\ell^{\mathrm{proxy}}[:,j]\widehat z_{\ell j}^{\mathrm{proxy}}(h),\qquad \bar a_{\ell i}^{(t)}=\frac{a_{\ell i}^{(t)}}{\max(\sum_i a_{\ell i}^{(t)},10^{-30})}.
$$

- $j$: Candidate original neuron index, restricted to currently BF16 neurons at selection time.
- $h$: Input captured from the current complete student's prefix.
- $\delta y$: BF16-minus-proposed-low-bit contribution perturbation proxy.
- $\widehat D^{\mathrm{proxy}},\widehat z^{\mathrm{proxy}}$: Quantized candidate reference weights/activation using the current bit-depth format.
- $\bar a$: Within-layer relevance normalization already used by V15.1.

Compute the same three score terms:

$$
B_{\ell j}^{(t)}=\mathbb E_F\|\delta y_{\ell j}^{(t)}\|_2^2,\qquad E_{\ell j}^{(t)}=\mathbb E_F\sum_i\bar a_{\ell i}^{(t)}(u_{\ell i}^T\delta y_{\ell j}^{(t)})^2,\qquad T_{\ell j}^{(t)}=\mathbb E_F\frac{((g_\ell^{(t)})^T\delta y_{\ell j}^{(t)})^2}{\max(\|g_\ell^{(t)}\|_2^2,10^{-30})},\qquad S_{\ell j}^{(t)}=B_{\ell j}^{(t)}+\lambda d_\ell E_{\ell j}^{(t)}+\mu T_{\ell j}^{(t)},\qquad \lambda=\mu=1.
$$

- $\mathbb E_F$: Uniform mean over V15.1's sampled fit-option positions.
- $B_{\ell j}^{(t)}$: Contribution-output squared-error term, unrelated to the byte functions introduced below.
- $E_{\ell j}^{(t)}$: DEU-weighted perturbation term.
- $T_{\ell j}^{(t)}$: Gradient-projection term normalized by the squared gradient norm.
- $d_\ell$: Original hidden width, 2,560 for Qwen3-4B.
- $S_{\ell j}^{(t)}$: Current neuron score, used only for ranking within its layer.
- $\lambda,\mu$: Existing V15.1 weights, both fixed to 1.

Use the existing V15.1 channel-score implementation rather than adding a new score formula, log transform, or cross-layer normalization. On an unchanged original BF16 model, current-state relevance, gradients and scores must match V15.1. After quantization, those values must respond to the actual changed model. Lower scores are preferred among the still-BF16 candidates in each layer.

The full-order Down proxy differs from selected-column deployment grouping. Rebuilding a larger low-bit branch can change scales and codes for previously selected Down columns. Full-student measurement at the next round sees the resulting actual model; the proxy is not an exact per-action loss guarantee.

## 8. Uniform per-layer counts and exact storage targets

Use 36 equal-width Qwen3-4B MLPs with intermediate width $m=9728$. Every layer has exactly the same selected count at each round. The bit format determines actual storage, so a whole-model saving of 0.4 does not mean selecting 40% of MLP neurons.

$$
q_b=64b/8+4,\qquad \mathcal B_{\ell,b}(k)=6d_\ell(m-k)+2k\left\lceil d_\ell/64\right\rceil q_b+d_\ell\left\lceil k/64\right\rceil q_b+4k,\qquad \mathcal B_{\mathrm{unif},b}(k)=\mathcal B_{\mathrm{fixed}}+\sum_{\ell=0}^{L-1}\mathcal B_{\ell,b}(k).
$$

- $b$: Selected bit depth, 1 by default or 2 for the control.
- $q_b$: Packed codes and FP32 scale bytes per group of 64.
- $k$: Common selected count in every layer.
- $L$: Layer count, 36.
- $\mathcal B_{\ell,b}$: Actual registered MLP tensor bytes, including BF16 slices, code/scale padding, and INT32 original indices.
- $\mathcal B_{\mathrm{fixed}}$: Original non-MLP registered bytes, deduplicating tied storage and preserving native buffers.
- $\mathcal B_{\mathrm{unif},b}$: Full deployed bytes at the common count.
- $\lceil\cdot\rceil$: Integer ceiling.

For final requested saving $\rho$ and round count $N=32$, use a linear saving schedule:

$$
\rho_t=\rho\frac{t}{N},\qquad H=\min(1048576,\lfloor0.001\mathcal B_0\rfloor),\qquad C_t=\lfloor(1-\rho_t)\mathcal B_0\rfloor-H,\qquad \tau=0.005.
$$

- $\rho$: Final requested whole-model storage saving, 0.20, 0.30, 0.40 or 0.50.
- $N$: Predeclared importance-refresh rounds.
- $t$: Round number, from 1 to $N$.
- $\mathcal B_0$: Fresh original registered bytes.
- $H$: Header reserve inside the allowed saving tolerance.
- $C_t$: Maximum registered bytes for this scheduled round.
- $\tau$: Maximum oversaving fraction of original bytes.

Choose the smallest common integer count satisfying the current schedule without undoing previous selections:

$$
k_t=\min\left\{k\ge k_{t-1}:\mathcal B_{\mathrm{unif},b}(k)\le C_t,\quad \rho_t\le1-\mathcal B_{\mathrm{unif},b}(k)/\mathcal B_0\le\rho_t+\tau\right\},\qquad k_0=0.
$$

- $k_t$: Common count after this round.
- $k_{t-1}$: Common previous count; it is not chosen independently for each layer.
- $\lfloor\cdot\rfloor$: Integer floor.

Scan every common count because Down padding makes bytes nonmonotonic. Equal widths and storage geometry are required by this version. Fail explicitly if no legal common count exists. Do not switch to nonuniform allocation or loosen the total target. Very fine schedules can have count plateaus; log rounds adding no neurons rather than claiming a changed model.

## 9. One complete refresh-and-quantize round

1. Start from the actual current student and record its selected-membership state hash.
2. Recompute all fit-option likelihoods and margin coefficients on this student.
3. Run a complete current-student forward/backward pass with frozen weights; capture current inputs, current gated activations and MLP-output gradients at the fixed sampled positions.
4. Recompute relevance and V15.1 candidate scores in every layer. Do not replace these measurements with a cached original-teacher importance array.
5. Compute the common count $k_t$ from exact bytes.
6. In each layer, rank currently BF16 neurons by increasing fresh score, then original index for exact ties. Add exactly $k_t-k_{t-1}$ neurons to that layer's low-bit membership.
7. Rebuild changed packed branches from original master weights and the complete sorted membership. Previous memberships remain selected; no restoration or cross-layer count exchange occurs.
8. Verify identical counts across layers, nested masks, actual bytes against the storage scan, and scheduled saving/tolerance. Compute fixed-original-teacher selection KL as a diagnostic.
9. Save current-score arrays, metadata, count-selection scan, committed membership state, and the latest resumable packed checkpoint. Begin the next importance measurement only after the current packed state is committed.

This refreshes the ranking after actual model changes. Repeatedly sorting the same original-teacher scores, updating only activation inputs, or recalculating only local errors does not satisfy this version's main requirement.

## 10. Teacher KL, evaluation, and guarantees

Keep original-teacher option posteriors fixed on the held-out selection questions. Reuse these diagnostic targets across rounds and storage targets only with matching original model and calibration tensors:

$$
\mathcal J_t=\frac{1}{|\mathcal D_S|}\sum_{x\in\mathcal D_S}\sum_{c\in\mathcal C(x)}p_0(c\mid x)\log\frac{p_0(c\mid x)}{p_t(c\mid x)}.
$$

- $\mathcal D_S$: Complete held-out selection questions.
- $\mathcal C(x)$: Complete answer-option set.
- $p_0$: Fixed original-teacher option posterior from continuation loglikelihoods.
- $p_t$: Current committed student's posterior after round $t$.
- $\mathcal J_t$: Diagnostic teacher-choice KL.

KL is monitored, not used to accept/reject the required quantization step. It need not decrease with increasing compression, and no monotonic accuracy improvement is claimed. There is no post-hoc KL exchange phase in this version. This isolates iterative current-state importance rather than adding another recovery policy.

After the final round, evaluate the target official split first and then all seven transfer tasks. Preserve `acc` and every available `acc_norm` separately. Use identical task formatting, zero-shot complete-continuation evaluation and official splits to the existing V15.1 campaign. Test scores never choose iteration count or memberships.

Each dataset/target starts from a fresh original BF16 model; original SVD factors and original-teacher diagnostic targets can be reused where compatible. Current gradients, relevance and neuron scores cannot be reused across different student states.

## 11. Checkpoints, auditing, and recovery

Store per-round current fit likelihoods and margin coefficients, signed margin mean, per-layer gradient SHA-256 fingerprints, reference-DEU relevance, candidate-score terms, within-layer remaining-neuron orders, common-count byte scan, selected counts, masks/state hashes, original-teacher KL, achieved bytes and scheduled saving.

Full sampled inputs and gradients are transient CPU calibration data; release them after computing that round's scores. Persist their gradient fingerprints and the resulting importance arrays. Do not retain full copies of every round's dequantized weights or full feature tensors by default. Original packed inference remains the deployed format.

Keep only the latest committed-round student checkpoint per unfinished target, plus its complete round history, settings and source fingerprints. On resume, validate those fields, reconstruct original master weights from the backbone, restore committed student MLPs and native runtime buffers, verify the membership hash, and recompute importance from that restored current student. Do not reuse an uncommitted round's score arrays to advance another state. Atomic checkpoint replacement preserves the preceding committed round if a write fails.

Save the final packed checkpoint and verify exact pre/post-reload probe outputs, original non-MLP tensor identity, actual registered bytes, native FP32 RoPE buffers and final selection KL. Check serialized saving against the requested target and 0.005 maximum oversaving tolerance. Remove the redundant latest-round checkpoint only after the final checkpoint passes verification.

Measure final relative MLP output error on current-prefix fit inputs and report the existing 0.05 quality diagnostic honestly. A finite budget-feasible model may fail quality diagnostics and still receive official evaluation; do not lower its requested target silently.

## 12. Defaults, implementation, and controls

| Setting | Primary default |
| --- | --- |
| Backbone | Qwen/Qwen3-4B |
| Primary / controlled weight precision | 1 bit / 2 bits |
| Requested whole-model storage savings | 0.20, 0.30, 0.40, 0.50 |
| Layer allocation | One equal common count across all equal-width MLPs |
| Iteration count / schedule | 32 / linear whole-model saving targets |
| Calibration tokens / seed | 64,000 per dataset / 0 |
| Sampled fit position | V15.1 one deterministic answer-prediction position per option |
| Maximum option length / selection option cap | 512 / 64, preserving complete groups |
| Reference Down SVD rank / oversampling / power iterations | 128 / up to 16 / 2 |
| Channel-score formula and weights | V15.1 unchanged; lambda and mu both 1 |
| Recomputed each round | Current likelihoods, margin coefficients, inputs, gated activations, gradients, relevance, scores |
| Frozen analysis components | Original BF16 master weights and reference SVD basis |
| Low-bit format / scale dtype / index dtype | Group size 64 / FP32 / INT32 |
| Soft bounds or penalties | None |
| Global adaptive layer-count allocation | None |
| Weight or scale training | None |
| Post-hoc KL exchanges | None |
| Allocation figures | ARC-C only; one main panel |
| Experiment execution | tmux when launched |

Implementation lives in `methods/stripv15_5/`; the public entry is `run_stripv15_5.py`; the GPU0 one-bit launcher is `cmd/stripv15_5_reasoning/run_1bit.sh`. Focused checks are in `tests/test_stripv15_5.py`. Results use `stripv15_5_1bit` or `stripv15_5_2bit` under existing `outputs/`, `logs/summaries/` and `npz_artifacts/` roots. Dynamic English reports are under `docs/reports/`. Algorithm identity is `mlp_currentstate_iterative_deu_int1_uniform_layers_v1` or the 2-bit counterpart.

Compare with V15.1 at matched requested and measured bytes. A one-round V15.5 control uses the same code path with `--rounds 1`; it isolates the iterative refresh schedule without changing the score formula or count policy. The original V15.1's local count selection and tiny rounding differences remain documented baseline differences. Every extra refresh uses additional calibration compute; report elapsed time and round count rather than claiming equal computation.

Verify original-state score/relevance/gradient agreement with V15.1, changed gradients and scores after actual mixed-precision model changes, frozen packed input derivatives on CPU/CUDA, uniform counts independent of cross-layer score scales, mask nesting, exact scheduled bytes, latest-round recovery and final checkpoint equivalence.

## 13. Limits

First-order/projection scores and fixed reference DEUs remain approximations. A single sampled position may miss relevant token effects. Uniform layer allocation deliberately prevents extra protection for a sensitive layer through smaller counts. Selected-column regrouping can change older low-bit values as the mask grows. The schedule is monotonic in membership and cannot reverse an early poor choice.

Current-state importance updates require repeated complete-model forward/backward passes and are substantially more expensive than CPU-only mask exchanges or one original-teacher extraction. Input-gradient reconstruction limits temporary dequantized-weight memory but does not remove backward activation costs. No improvement at aggressive 1-bit coverage is guaranteed; new pretrained experiments are needed.
