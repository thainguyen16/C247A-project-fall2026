# Baseline results: original TDS CNN, 150 epochs

Original emg2qwerty `tds_conv_ctc` model, single_user split, seed 1501, batch size 32,
150 epochs, greedy CTC decoder. The best validation-CER checkpoint was re-evaluated on
the held-out test session in a separate test-only run.

- `summary.json`: best-epoch validation metrics and test metrics
- `train_150ep/metrics_per_epoch.csv`: per-epoch train/validation loss and error rates
- `train_150ep/`, `test_eval/`: Hydra configs, run logs, and hyperparameters

Checkpoints and TensorBoard event files are not committed. The augmentation experiments in
`data_augmenting/` use a 40-epoch budget and must be compared with their own 40-epoch native
control, not with this 150-epoch baseline.
