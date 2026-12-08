# Training-data efficiency (Dhruv)

Trains the unmodified TDS baseline from the course repo
(Calvin-Pang/emg2qwerty) on nested subsets of the 16 training sessions of
subject 89335547: the first 4, 8, 12 and 16 sessions in the order listed in
`config/user/single_user.yaml`. Validation and test sessions are unchanged.
No model or training code was modified; every run calls `emg2qwerty.train`.

Recipe for every run: `model=tds_conv_ctc`, `decoder=ctc_greedy`,
`batch_size=8`, `trainer.max_epochs=30`, seed 1501, and the repo's default
online augmentations (band rotation, temporal jitter, SpecAugment). No offline
augmentation. Runs were trained on a Colab T4 GPU.

## Files

| File | Purpose |
|---|---|
| `data_efficiency.ipynb` | First run: trains 4, 8 and 12 sessions, plots validation CER. |
| `data_efficiency_final.ipynb` | Rerun: trains each subset and evaluates its best checkpoint on the test session. Set up for 16, 12, 8 and 4 sessions; only 16 and 12 were run. |
| `config/single_user_{4,8,12}.yaml` | Subset splits (copy into `config/user/` of the course repo). Both notebooks also regenerate them. |
| `results/first_run/data_efficiency_summary.json` | Best validation CER, best epoch and training CER for 4/8/12/16 sessions. |
| `results/first_run/per_epoch_cer.json` | Per-epoch validation and training CER extracted from the TensorBoard logs (used for the report figure). |
| `results/first_run/data_efficiency.png` | Figure produced by the first-run notebook. |
| `results/rerun_12_16/result_{12,16}.json` | Rerun results, including test CER. |

The 16-session first-run result comes from the baseline control run trained
earlier with the same recipe (batch 8, 30 epochs, seed 1501), not from
`data_efficiency.ipynb`; that notebook reads its logs for the comparison.

## Where each reported number comes from

| Sessions | Hours | Best val CER | Test CER | Source |
|---|---|---|---|---|
| 4 | 1.07 | 77.56% | - | `results/first_run/` |
| 8 | 2.19 | 28.25% | - | `results/first_run/` |
| 12 | 3.24 | 22.15% (rerun 21.87%) | 22.63% | `first_run/`, `rerun_12_16/result_12.json` |
| 16 | 4.27 | 19.38% (rerun 19.18%) | 21.40% | `first_run/`, `rerun_12_16/result_16.json` |

## Reproducing

1. Open either notebook in Colab with a GPU runtime and Google Drive mounted.
2. In the first code cell, set `DRIVE_DIR` to the Drive folder that holds the
   course repo with the 18 subject-89335547 `.hdf5` files in `data/`.
3. Run all cells. `data_efficiency_final.ipynb` skips any run that already has a
   `result.json` on Drive.
