# Dyck Transformers

This repository contains my implementation for the lab on Transformers and Dyck languages.

The code is split into two parts:

- `dyck_transformers/`: reusable core code for data generation, the Transformer model, and the deterministic PDA baseline.
- `experiments/`: runnable experiment scripts for detection, correction, OOD evaluation, attention analysis, probing, fine-tuning, and curriculum learning.

Generated datasets are written to `data/`, and experiment outputs are written to `runs/`.
The report figures are collected in `figures/`.

## Setup

The project uses `pixi`.

```bash
pixi install
```

## Main Commands

Generate the synthetic datasets:

```bash
pixi run data
```

Train the binary Dyck error detector:

```bash
pixi run train-detect
```

Train the correction model:

```bash
pixi run train-correct
```

Run the main evaluation and analysis scripts:

```bash
pixi run ood
pixi run baseline-ood
pixi run finetune-n5
pixi run attention
pixi run attention-errors
pixi run attention-rollout
pixi run probes
pixi run probe-errors
pixi run curriculum
```

## File Map

- `dyck_transformers/data.py`: Dyck data generation, corruption types, tokenisation, and correction labels.
- `dyck_transformers/model.py`: Transformer encoder used for detection, correction, attention analysis, and probing.
- `dyck_transformers/baseline.py`: exact stack-based Dyck recogniser.
- `dyck_transformers/config.py`: shared paths and model configuration.
- `experiments/train_detect.py`: binary error detection and training curves.
- `experiments/train_correct.py`: token-level correction model.
- `experiments/evaluate_ood.py`: OOD evaluation by depth and sequence length.
- `experiments/evaluate_baseline.py`: deterministic PDA baseline.
- `experiments/fine_tune_n5.py`: fine-tuning on 500 examples with depth `n=5`.
- `experiments/attention_analysis.py`: attention matrices and matched-pair attention scores.
- `experiments/attention_errors.py`: attention behaviour on erroneous strings.
- `experiments/attention_rollout.py`: attention rollout to `[CLS]`.
- `experiments/probing.py`: global and local depth probes.
- `experiments/probe_errors.py`: probe-based error localisation.
- `experiments/train_curriculum.py`: curriculum learning experiment.

## Outputs

The scripts save metrics as `.json` files and figures as `.png` files under `runs/`.
These outputs can be regenerated from the scripts, so they do not need to be committed unless the report needs to reference the exact generated figures.
