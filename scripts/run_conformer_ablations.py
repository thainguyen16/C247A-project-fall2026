import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf

from read_comparison import best_validation_cer


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = PROJECT_DIR / "logs/comparison-20261206-031229-311724"
COLAB_DATA_CACHE = Path("/content/emg2qwerty-session-data")
TRAINING_SWEEP = ("kernel", "depth", "short_masks", "jitter", "lr", "warmup", "dropout")


def find_data_dir(config, override):
    filenames = {
        f"{entry.session}.hdf5"
        for split in ("train", "val", "test")
        for entry in config.dataset[split]
    }
    candidates = [override] if override else [COLAB_DATA_CACHE, PROJECT_DIR / "data"]
    for folder in candidates:
        if all((folder / name).is_file() for name in filenames):
            return folder.resolve()
    raise ValueError("Required HDF5 sessions are missing. Check the data folder or pass --data-dir.")


def prepare_variant(reference, data_dir, run_dir, setting, value):
    config = OmegaConf.create(OmegaConf.to_container(reference, resolve=False))
    OmegaConf.update(config, setting, value)
    config.dataset.root = str(data_dir)
    config.trainer.default_root_dir = str(run_dir)
    config.trainer.limit_test_batches = 0
    config.train = True
    config.checkpoint = None
    for callback in config.callbacks:
        if callback._target_ == "pytorch_lightning.callbacks.ModelCheckpoint":
            callback.dirpath = str(run_dir / "checkpoints")

    run_dir.mkdir()
    OmegaConf.save(config, run_dir / "ablation.yaml")
    return [
        sys.executable, "-m", "emg2qwerty.train",
        "--config-path", str(run_dir), "--config-name", "ablation",
        f"hydra.run.dir={json.dumps(str(run_dir))}",
        "hydra.job.chdir=true", "hydra.output_subdir=hydra_configs",
    ]


def write_report(path, config, rows, reference_cer, checkpoint_report):
    text = "# Conformer validation experiments\n\n"
    if len(rows) > 2:
        text += (
            "We changed one setting per Conformer training run and kept the reference "
            "data split, input features, decoder, epoch budget, and seed. "
            f"Each variant used {config.trainer.max_epochs} epochs, batch size "
            f"{config.batch_size}, and seed {config.seed}. We selected the checkpoint "
            "with the lowest validation CER.\n\n"
        )
    text += (
        "| Model | Change from reference Conformer | Best validation CER | "
        "CER change vs. reference (pp) |\n"
        "|---|---|---:|---:|\n"
    )
    for label, change, cer in rows:
        text += f"| {label} | {change} | {cer:.2f}% | {cer - reference_cer:+.2f} |\n"
    if checkpoint_report.is_file():
        text += "\n" + checkpoint_report.read_text(encoding="utf-8")
    path.write_text(text, encoding="utf-8")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run controlled Conformer ablations.")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--experiment", default="mask", choices=(
        "mask", "both", "checkpoint", "training", "all", *TRAINING_SWEEP,
    ))
    parser.add_argument("--checkpoint", type=Path, help="Override the reference's best checkpoint for analysis.")
    args = parser.parse_args()

    reference_dir = args.reference.resolve()
    conformer_dir = reference_dir / "conformer_ctc"
    saved_config = conformer_dir / "hydra_configs/config.yaml"
    if not saved_config.is_file():
        parser.error(f"Saved Conformer config missing at {saved_config}")
    config = OmegaConf.load(saved_config)
    if config.module._target_ != "emg2qwerty.lightning.ConformerCTCModule":
        parser.error("The saved reference must be a ConformerCTCModule run.")

    try:
        data_dir = find_data_dir(config, args.data_dir)
        reference_cer = best_validation_cer(conformer_dir)
        tds_cer = best_validation_cer(reference_dir / "tds_conv_ctc")
    except ValueError as error:
        parser.error(str(error))

    masks = config.specaug.n_time_masks
    layers = config.module.num_layers
    variants = {
        "mask": ("Lighter time masking", "specaug.n_time_masks", 1),
        "kernel": ("Shorter convolution", "module.kernel_size", 15),
        "depth": ("Extra Conformer block", "module.num_layers", layers + 1),
        "short_masks": ("Shorter time masks", "specaug.time_mask_param", 12),
        "jitter": ("Less wrist jitter", "temporal_jitter.max_offset", 60),
        "lr": ("Lower learning rate", "optimizer.lr", 0.0005),
        "warmup": ("Shorter warmup", "lr_scheduler.scheduler.warmup_epochs", 5),
        "dropout": ("More dropout", "module.dropout", 0.2),
    }
    selected = {
        "both": ("mask", "depth"),
        "checkpoint": (),
        "training": TRAINING_SWEEP,
        "all": TRAINING_SWEEP,
    }.get(args.experiment, (args.experiment,))
    for name in selected:
        _, setting, value = variants[name]
        if OmegaConf.select(config, setting) == value:
            parser.error(f"The reference already uses {setting}={value}.")

    group_dir = reference_dir.parent / f"conformer-ablations-{datetime.now():%Y%m%d-%H%M%S-%f}"
    group_dir.mkdir()
    rows = [
        ("TDS baseline", "Architecture baseline", tds_cer),
        ("Reference Conformer", f"{layers} blocks, up to {masks} time masks", reference_cer),
    ]
    env = dict(os.environ, MPLBACKEND="Agg")
    report = group_dir / "results.md"
    checkpoint_report = group_dir / "checkpoint_analysis.md"
    if args.experiment in {"checkpoint", "all"}:
        command = [
            sys.executable, "-m", "scripts.evaluate_conformer_checkpoint",
            "--run-dir", str(conformer_dir), "--data-dir", str(data_dir),
            "--report", str(checkpoint_report),
        ]
        if args.checkpoint:
            command.extend(["--checkpoint", str(args.checkpoint.resolve())])
        subprocess.run(command, cwd=PROJECT_DIR, env=env, check=True)
        write_report(report, config, rows, reference_cer, checkpoint_report)

    for name in selected:
        label, setting, value = variants[name]
        old_value = OmegaConf.select(config, setting)
        description = f"`{setting}` from {old_value} to {value}"
        run_dir = group_dir / name
        command = prepare_variant(config, data_dir, run_dir, setting, value)
        print(f"{label}: {description}. Saving to {run_dir}", flush=True)
        subprocess.run(command, cwd=PROJECT_DIR, env=env, check=True)
        rows.append((label, description, best_validation_cer(run_dir)))
        write_report(report, config, rows, reference_cer, checkpoint_report)

    print(f"Report table saved to {report}")


if __name__ == "__main__":
    main()
