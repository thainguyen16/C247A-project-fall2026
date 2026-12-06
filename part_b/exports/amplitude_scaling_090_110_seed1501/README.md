# amplitude_scaling_090_110: offline training-data augmentation

This is a candidate augmentation, not a demonstrated CER improvement.
The original 16 training sessions each have one fixed augmented view; recordings
are replaced in this experimental dataset, not appended to the original data.
Validation and test files are byte-for-byte copies of their native recordings.
All timestamps, keylogger labels, HDF5 metadata, and session filenames are retained.

Policy: {"gain_max": 1.1, "gain_min": 0.9, "kind": "amplitude_scaling", "name": "amplitude_scaling_090_110"}
Seed: 1501

## Partner setup

Unzip this entire directory. Install the original project's requirements in its
Python environment, then run the commands below using that environment's Python.
The generation notebook needs only NumPy, h5py, PyYAML, and Matplotlib; training
still requires the original repository and its PyTorch/Lightning dependencies.
The exported HDF5 data works with the original single_user split and data loader.
No repository source or configuration files need to be edited.

```bash
python "amplitude_scaling_090_110_seed1501/train_variant.py" --repo /path/to/emg2qwerty --dry-run
python "amplitude_scaling_090_110_seed1501/train_variant.py" --repo /path/to/emg2qwerty --epochs 150
```

The default data root is this export's `data/` folder. Run from the parent of this
directory, or use the script's full path. Change the epochs identically for every
condition. Use fresh training runs with the same seed, architecture, batch size,
optimizer, schedule, decoder, and augmentation configuration.

Run the native-data control once using the same helper and settings:

```bash
python "amplitude_scaling_090_110_seed1501/train_variant.py" --repo /path/to/emg2qwerty --epochs 150 --data-root /path/to/native/data --label native_baseline
```

The repository's normal online electrode rotation, temporal jitter, and SpecAugment
remain enabled for BOTH the native control and each offline dataset. Therefore this
experiment measures an additional offline policy on top of the supplied training
pipeline. Do not separately disable existing augmentation in just one condition.

Training runs skip held-out testing (`+trainer.limit_test_batches=0`) and report
validation CER for policy selection. `runs/.../console.log` keeps full output;
`results.json` captures the original entry point's final metrics when parsing succeeds.
The normal Lightning logs and checkpoints are in the same unique run directory.
The baseline checkpoint is selected on validation CER by the original implementation.
A lower validation CER supports improvement; generating this dataset alone does not.

After selecting a policy/checkpoint using validation, evaluate the held-out session:

```bash
python "amplitude_scaling_090_110_seed1501/train_variant.py" --repo /path/to/emg2qwerty --phase test --checkpoint /path/to/selected.ckpt --epochs 150
```

For a native-data model, also pass `--data-root /path/to/native/data --label native_baseline`.
Do not compare repeated test-set results while tuning policies. Keep windowed validation
CER separate from the original full-session test CER. If reporting IER/DER, use the known
metric-label correction consistently; it does not change CER or CTC loss.

`manifest.json` records parameters, random seeds, source hashes, and configuration hashes.
`integrity_report.json` records metadata/timestamp preservation and output hashes.
`COMPLETE.json` exists only after export validation and source-integrity checks pass.
Treat `*.partial.hdf5` files and any directory without COMPLETE.json as unfinished.
Rerun with a new batch identifier after a failed/interrupted export; files are never
silently overwritten. These are actual independent copies, not symlinks or hard links.
