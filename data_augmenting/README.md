# Data augmentation: partner handoff

Use **[data_processing_rev2.ipynb](data_processing_rev2.ipynb)**. It is self-contained:
the exporter and the generated GPU-host training helper are embedded in the notebook.
All our augmentation notebooks, evidence, and validation files now live here.

## What changed after inspecting the real results

The results were on the group repository's `augmentation-results` branch, commit
`731c58737e2251284caa4bdaab29d2f319d24896`. All four runs used the same original
online augmentations, seed 1501, batch 32, Adam 1e-3, a 40-epoch warmup/cosine
schedule, and best-validation-CER checkpoint selection. Held-out testing was off.
The native control's verified validation CER is **22.2419%**. See
[the audit](results/rev1/AUDIT.md) and [machine-readable results](results/rev1/audit.json).

Rev2 has only **two augmentation methods**, plus the native control:

| Method | New settings |
|---|---|
| Amplitude scaling | Gains 0.95–1.05 on 25% of four-second raw blocks |
| Local Gaussian noise | Noise standard deviation 1% of each block/channel's RMS, on the same 25% of blocks |

At least 75% of raw blocks remain exactly native. Perturbations taper to zero at
block edges. Permanent channel dropout is retired. Training windows can straddle
blocks, so this is not a 25% per-example online application probability. Offline
changes stay fixed across epochs. These are **unvalidated candidates**, not known
optimal settings or guaranteed improvements.

## Setup, storage, and export

1. Have the original repository/configs and all 18 native subject-89335547 files.
   Put this folder inside that repository, or set `PROJECT_DIR` explicitly.
2. Use a Jupyter/Colab CPU kernel. If needed, install
   `pip install -r data_augmenting/requirements-processing.txt`.
   Training separately requires the original project's full environment.
3. Set `PROJECT_DIR` to the directory containing `config/`, `emg2qwerty/`, and
   `data/`. Set **`BUILD_DATASETS=True`** and Run All. Default `False` runs previews
   and temporary integrity checks only. `CREATE_ZIPS=True` adds optional ZIP files.
4. A finished export has `COMPLETE.json`. Missing marker or partial files means
   unfinished; choose a new batch identifier after an interrupted export.

The native dataset occupies about **4.4 GiB** and stays untouched. Two independent
exports add **8.8 GiB**; reserve **10 GiB additional free space** (about 10.7 GB).
With ZIPs, reserve **20 GiB additional** (about 21.5 GB). Model checkpoints/logs
are extra. Each new export batch adds another set of datasets.

Default paths:

```text
<PROJECT_DIR>/data_augmenting/processed_datasets/data_processing_rev2_<UTC timestamp>/
    amplitude_scaling_095_105_mix25_seed1501/data/
    gaussian_noise_local_rms001_mix25_seed1501/data/
```

Each method directory also contains a manifest/integrity report, split/transform
snapshots, `README.md`, and `train_variant.py`. Set `OUTPUT_ROOT` to a separate
larger drive if needed. Originals are opened read-only; validation/test copies,
timestamps, labels, and the original 16/1/1 split are preserved.

## Partner model training

Use the training environment's Python:

```bash
python /path/to/method/train_variant.py --repo /path/to/emg2qwerty --dry-run
python /path/to/method/train_variant.py --repo /path/to/emg2qwerty --epochs 40
```

The helper runs the original CNN on the adjacent `data/` folder, with the same
online augmentation as the prior control. Logs/checkpoints are under the method's
`runs/` directory; `console.log` retains output and `results.json` captures final
metrics when parsing succeeds. Training skips test batches. Select on validation
CER, then use the generated README's final-test command for selected checkpoints.

For another architecture, use its own trainer with `dataset.root=<method>/data`
and the original `single_user.yaml` split. Select one method per experiment;
do not merge the two datasets. Reuse the prior native control only when the
environment and training settings match; otherwise run one native control.
The default is two new 40-epoch runs, not another 150-epoch grid. No improvement
has yet been measured for rev2. Keep the verified negative rev1 findings.

## Files and local verification

- `archive/`: unchanged rev1 notebook.
- `results/rev1/`: audit, comparison CSV, and exact copied group-branch artifacts.
- `validation/rev1/`: prior integrity checks and policy-severity measurements.
- `validation/rev2/`: results from the current local checks.
- `tests/`: regression tests for source isolation, clean blocks, local RMS,
  deterministic exports, ZIPs, metadata, and partner commands.
- `processed_datasets/`: generated large data; excluded from Git.

From the original repository, using the project environment:

```bash
python -m pytest -p no:rerunfailures data_augmenting/tests -q
```

For an AI agent: use rev2, set the paths/flags, execute checks and requested
exports, and report completed directories. Do not overwrite native data, alter
the original model/split/training configuration, or launch GPU training during
generation. The required architecture comparison is separate from this work.
