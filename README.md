# Iterative Re-scored Neuron Quantization in the FFN (Ver.15.5)

Mixed-precision compression of the MLP (FFN) blocks of **Qwen3-4B**. Each MLP neuron (row *j* of `gate_proj` and `up_proj`, column *j* of `down_proj`) is kept in BF16 or quantized to 1 bit (sign + mean|w| per group of 64). The model is compressed over 32 rounds. In each round the current mixed model is re-scored on calibration data, and the lowest-scoring BF16 neurons in every layer are quantized. No weights are retrained.

Neuron score: output error energy + λH · error on the task-relevant SVD directions of `down_proj` + μ · error along the answer gradient.

## Layout

- `run_stripv15_5.py`: entry point (`--tasks`, `--savings`, `--rounds`, `--resume`)
- `methods/stripv15_5`: v15.5 method (builds on the earlier `methods/stripv*` modules it imports)
- `core/`, `models/`, `accel/`, `data_processing/`: shared runtime, model wrappers, data loading
- `scripts/`: evaluation, audits, neuron maps, tables and figures
- `docs/reports/`: final report (`v15_5_final_report_20261222.md`), per-run reports, tables and figures
- `logs/summaries/`: per-run summaries, metrics and audits

## Usage

```bash
python run_stripv15_5.py --run my_run --tasks arcc --savings 0.2 0.3 0.4 0.5 --rounds 32
```

Checkpoints and per-round artifacts (`outputs/`, `npz_artifacts/`) are not included.

## Acknowledgement

Based on the STRIP codebase at https://github.com/FengZhiQuan1046/STRIP_2026.
