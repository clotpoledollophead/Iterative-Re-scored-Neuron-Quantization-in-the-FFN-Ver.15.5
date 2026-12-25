# V15.5 current-state importance with uniform layer counts

Preserve V15.1's score formula, one-position calibration protocol and approximately average layer allocation. At every iteration, recompute option likelihoods, margin coefficients, current inputs/gated activations, whole-student gradients, DEU relevance and candidate scores. Then quantize the lowest-scoring remaining neurons within each layer until every layer reaches the same exact-byte-derived count.

Default schedule: 32 rounds, Qwen3-4B, 1-bit MLP groups, and whole-model saving targets 0.2/0.3/0.4/0.5. No soft bounds, penalties, cross-layer count allocation, weight/scale training or final KL exchanges are used. Original reference SVD factors stay fixed; current importance measurements are never loaded from an original-teacher score cache.

`autograd.py` keeps packed forward execution unchanged and supplies only the frozen linear's input derivative during calibration. `scoring.py` performs fresh whole-model measurements. `runtime.py` selects common layer counts and commits nested memberships. `data.py` preserves V15.1 calibration. `plotting.py` exports ARC-C-only single-panel allocation figures.

Example command to run in tmux when GPU0 is available:

```bash
bash cmd/stripv15_5_reasoning/run_1bit.sh --run RUN_ID --tasks arcc --savings 0.3 0.4 --rounds 32
```

Omit task/target overrides for the full eight-dataset, four-target campaign. Official evaluation is target-first, then all seven transfer datasets. Live English reports use `docs/reports/RUN_ID.md`. Per-round scores and provenance use `npz_artifacts/stripv15_5_1bit/`; checkpoints/predictions use `outputs/stripv15_5_1bit/`. The latest committed-round checkpoint enables `--resume` with unchanged configuration/source fingerprints. Existing experiments are not stopped or replaced by implementing this version.

```bash
python -m unittest tests.test_stripv15_5 -v
RUN_V155_CUDA_TEST=1 CUDA_VISIBLE_DEVICES=0 python -m unittest tests.test_stripv15_5 -v
```

The complete method and symbol definitions are in `version_record/ver15.5.md`. Extra rounds require extra calibration forward/backward computation. Functional correctness does not establish pretrained accuracy improvements.
