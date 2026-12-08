"""Plot training curves of the CNN + LSTM model against the TDS baseline.

Reads the TensorBoard event files Lightning wrote during training and saves a
three-panel figure (training loss, validation loss, validation CER).

Usage:
    python plot_training_curves.py
    python plot_training_curves.py --out curves.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

PROJECT_DIR = Path(__file__).resolve().parent.parent
RUNS = {
    "TDS baseline": Path(__file__).resolve().parent / "results/tds_baseline",
    "CNN + LSTM": Path(__file__).resolve().parent / "results/cnn_lstm",
}


def load_scalars(log_dir: Path) -> dict[str, list[tuple[int, float]]]:
    """Read every scalar from all TensorBoard event files in a Lightning log dir."""
    series: dict[str, dict[int, float]] = {}
    for event_file in sorted(log_dir.glob("events.out.tfevents.*")):
        acc = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags()["scalars"]:
            series.setdefault(tag, {}).update({e.step: e.value for e in acc.Scalars(tag)})
    return {tag: sorted(points.items()) for tag, points in series.items()}


def per_epoch(scalars: dict, tag: str) -> tuple[list[int], list[float]]:
    """Map a once-per-epoch metric onto 1-based epoch numbers.

    The final val point logged after training (re-validating the best checkpoint)
    is dropped so there is exactly one point per epoch.
    """
    epochs_logged = len(scalars["train/CER"])
    values = [v for _, v in scalars[tag]][:epochs_logged]
    return list(range(1, len(values) + 1)), values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "training_curves.png")
    args = parser.parse_args()

    logs = {name: load_scalars(path) for name, path in RUNS.items()}

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, scalars in logs.items():
        steps, losses = zip(*scalars["train/loss"])
        axes[0].plot(steps, losses, label=name)
        axes[1].plot(*per_epoch(scalars, "val/loss"), marker=".", label=name)
        axes[2].plot(*per_epoch(scalars, "val/CER"), marker=".", label=name)

    axes[0].set(title="Training CTC loss", xlabel="Optimizer step", ylabel="CTC loss", yscale="log")
    axes[1].set(title="Validation CTC loss", xlabel="Epoch", ylabel="CTC loss", yscale="log")
    axes[2].set(title="Validation character error rate", xlabel="Epoch", ylabel="CER (%)", ylim=(0, 100))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")

    for name, scalars in logs.items():
        _, val_cer = per_epoch(scalars, "val/CER")
        best_epoch = min(range(len(val_cer)), key=val_cer.__getitem__) + 1
        test_cer = scalars.get("test/CER", [(None, float("nan"))])[-1][1]
        print(f"{name:>13}: best val CER {min(val_cer):.2f} (epoch {best_epoch}), test CER {test_cer:.2f}")


if __name__ == "__main__":
    main()
