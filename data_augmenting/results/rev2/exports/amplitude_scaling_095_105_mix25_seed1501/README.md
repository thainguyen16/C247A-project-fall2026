# amplitude_scaling_095_105_mix25: rev2 controlled augmentation

Candidate policy, not a demonstrated CER improvement. Compare to the verified 40-epoch,
seed-1501 native baseline (22.2419% validation CER) only when training settings/environment
match. Otherwise run the native control in the same environment first.

Policy: {"apply_fraction": 0.25, "block_rows": 8000, "fade_rows": 100, "gain_max": 1.05, "gain_min": 0.95, "kind": "amplitude_scaling", "name": "amplitude_scaling_095_105_mix25"}
Generation seed: 1501. The same selected raw blocks are used in both methods.
About 25% of four-second blocks are perturbed. All other blocks remain exactly native.
Noise is 1% of each selected block's channel RMS; amplitude gains are 0.95–1.05.
Perturbations taper to zero at block boundaries. No permanent channel dropout is used.
Fixed model windows can straddle raw blocks, so 25% selected blocks does not mean exactly
25% of training examples. Offline changes remain fixed across epochs.

## Train in the original project environment

The export uses the original filenames, HDF5 schema, and single_user.yaml split. Only
training raw EMG is changed; validation and test copies are byte-identical to native files.
Use the training environment's Python and a GPU host for practical speed:

```bash
python "amplitude_scaling_095_105_mix25_seed1501/train_variant.py" --repo /path/to/emg2qwerty --dry-run
python "amplitude_scaling_095_105_mix25_seed1501/train_variant.py" --repo /path/to/emg2qwerty --epochs 40
```

The script defaults to its adjacent data/ folder. Use full paths or run from this folder's
parent. It invokes the original CNN training entry point without editing repository files.
Existing online rotation, temporal jitter, and SpecAugment remain on in every condition.
Match model, batch size, seed, optimizer/schedule, decoder, and 40-epoch budget.
No repeated 150-epoch grid is required. Settings are candidates, not validated optima.

Native control (once, if needed):

```bash
python "amplitude_scaling_095_105_mix25_seed1501/train_variant.py" --repo /path/to/emg2qwerty --data-root /path/to/native/data --label native_baseline --epochs 40
```

Training skips held-out test batches. Original Lightning logs/checkpoints and console.log
are saved under runs/<unique-run>/; final validation metrics are parsed into results.json
when possible. Select the best checkpoint/policy using validation CER. Evaluate the selected
checkpoint on the held-out session only after finalizing the comparison:

```bash
python "amplitude_scaling_095_105_mix25_seed1501/train_variant.py" --repo /path/to/emg2qwerty --phase test --checkpoint /path/to/selected.ckpt --epochs 40
```

For another architecture, use its own trainer with dataset.root set to this export's data/
folder and the original split. Never combine both method directories into one condition.
Keep IER/DER correction consistent; it changes labels, not CER or CTC loss.

A completed export has COMPLETE.json, manifest.json, integrity_report.json, the original
split/transform snapshots, this README, and train_variant.py. Reports list selected blocks,
exact gains/noise scales, verified clean blocks, and source/output hashes. Missing COMPLETE
or partial files indicate an unfinished export. Native sources are opened read-only.
Exports are physical copies. Training uses extra checkpoint/log storage.
