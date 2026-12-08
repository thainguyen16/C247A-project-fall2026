import argparse
import math
import os
import subprocess
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf

from read_comparison import best_validation_cer
from run_conformer_ablations import (
    DEFAULT_REFERENCE,
    PROJECT_DIR,
    find_data_dir,
    prepare_variant,
)


DEFAULT_RATES = (0.0002, 0.0003, 0.0004, 0.0005, 0.00065, 0.0008, 0.001)
EARLIER_LR_RUN = "conformer-ablations-20261206-071514-261247/lr"
SAVED_CONFIG = "hydra_configs/config.yaml"


def comparable_settings(config):
    settings = OmegaConf.to_container(config, resolve=False)
    settings["optimizer"].pop("lr")
    settings["dataset"].pop("root", None)
    for key in ("default_root_dir", "limit_test_batches"):
        settings["trainer"].pop(key, None)
    for callback in settings["callbacks"]:
        if callback["_target_"] == "pytorch_lightning.callbacks.ModelCheckpoint":
            callback.pop("dirpath", None)
    return settings


def write_results(report, settings, results):
    ranked = sorted(results.items(), key=lambda item: item[1][0])
    lines = [
        "# Conformer learning-rate sweep",
        "",
        f"Each run used {settings.trainer.max_epochs} epochs, batch size "
        f"{settings.batch_size}, seed {settings.seed}, and the same reference settings "
        "apart from the optimizer learning rate. We ranked runs by best validation CER.",
        "",
        "| Learning rate | Best validation CER | Source |",
        "|---:|---:|---|",
    ]
    for rate, (cer, _, source) in ranked:
        lines.append(f"| {rate:g} | {cer:.2f}% | {source} |")
    rate, (cer, run_dir, _) = ranked[0]
    lines.extend([
        "",
        f"Best observed learning rate: `{rate:g}` ({cer:.2f}% validation CER).",
        f"Best run directory: `{run_dir}`",
    ])
    text = "\n".join(lines) + "\n"
    report.write_text(text, encoding="utf-8")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Sweep Conformer learning rates on Colab.")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--rates", nargs="+", type=float, default=DEFAULT_RATES)
    args = parser.parse_args()
    if any(not math.isfinite(rate) or rate <= 0 for rate in args.rates):
        parser.error("Every learning rate must be a finite positive number.")

    comparison_dir = args.reference.resolve()
    reference_dir = comparison_dir / "conformer_ctc"
    saved = reference_dir / SAVED_CONFIG
    if not saved.is_file():
        parser.error(f"Saved Conformer config missing at {saved}")
    config = OmegaConf.load(saved)
    if config.module._target_ != "emg2qwerty.lightning.ConformerCTCModule":
        parser.error("The saved reference must be a ConformerCTCModule run.")

    rates = list(dict.fromkeys(args.rates))
    results = {}
    earlier_dir = comparison_dir.parent / EARLIER_LR_RUN
    for run_dir, source in ((reference_dir, "Original reference"),
                            (earlier_dir, "Earlier LR ablation")):
        file = run_dir / SAVED_CONFIG
        if not file.is_file():
            continue
        previous = OmegaConf.load(file)
        rate = previous.optimizer.lr
        if rate not in rates or rate in results:
            continue
        if comparable_settings(previous) != comparable_settings(config):
            continue
        try:
            cer = best_validation_cer(run_dir)
        except ValueError:
            continue
        results[rate] = (cer, run_dir, source)
        print(f"Reusing learning rate {rate:g}: {cer:.2f}% from {run_dir}", flush=True)

    pending = [rate for rate in rates if rate not in results]
    if pending:
        try:
            data_dir = find_data_dir(config, args.data_dir)
        except ValueError as error:
            parser.error(str(error))

    sweep_dir = comparison_dir.parent / f"conformer-lr-sweep-{datetime.now():%Y%m%d-%H%M%S-%f}"
    sweep_dir.mkdir()
    report = sweep_dir / "results.md"
    if results:
        write_results(report, config, results)

    env = dict(os.environ, MPLBACKEND="Agg")
    for rate in pending:
        run_dir = sweep_dir / f"lr-{rate}"
        command = prepare_variant(config, data_dir, run_dir, "optimizer.lr", rate)
        print(f"Training learning rate {rate:g}. Saving to {run_dir}", flush=True)
        subprocess.run(command, cwd=PROJECT_DIR, env=env, check=True)
        results[rate] = (best_validation_cer(run_dir), run_dir, "New sweep run")
        write_results(report, config, results)

    print(f"Report saved to {report}")


if __name__ == "__main__":
    main()
