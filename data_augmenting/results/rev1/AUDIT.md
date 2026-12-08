# Verified rev1 results

Source: the locally available group repository's `augmentation-results` branch, commit `731c58737e2251284caa4bdaab29d2f319d24896`. The main checkout contains only its initial README; the branch snapshot is preserved in `source/part_b/`.

All four jobs used the same original CNN, seed 1501, batch 32, Adam 1e-3, 10-epoch warmup/cosine with a **40-epoch horizon**, greedy decoding, and the same online rotation, jitter, and SpecAugment. Their job configs differ only in `dataset.root`. Checkpoint selection used minimum validation CER; each reported result matches the selected checkpoint in its log. Test evaluation was disabled.

| Condition | Validation CER (%) | CTC loss | Change (pp) | Best epoch (1-based) |
|---|---:|---:|---:|---:|
| native_baseline | 22.2419 | 0.7280 | +0.0000 | 40 |
| amplitude_scaling_090_110_seed1501 | 22.4634 | 0.7649 | +0.2215 | 39 |
| gaussian_noise_rms005_seed1501 | 23.9034 | 0.7886 | +1.6615 | 40 |
| channel_dropout_1_per_band_seed1501 | 39.2113 | 1.2324 | +16.9694 | 38 |

These are controlled negative findings for the added **offline** policies. The native control already includes the original **online** augmentations. Rev2 is a new, unvalidated pair of hypotheses; these measurements cannot establish optimal new settings. The group snapshot includes consistency reports/hashes, not raw HDF5 payloads or checkpoint weights. No claim is made about the IER/DER counter direction without the partner's metric source.
