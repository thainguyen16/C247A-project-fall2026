import argparse
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


DEFAULT_RUN_DIR = (
    Path("/content/drive/MyDrive/emg2qwerty/logs")
    / "comparison-20261206-031229-311724"
)


def best_validation_cer(model_dir):
    log_dirs = {path.parent for path in model_dir.rglob("events.out.tfevents.*")}
    scores = []
    for log_dir in sorted(log_dirs):
        events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
        events.Reload()
        if "val/CER" in events.Tags()["scalars"]:
            scores.extend(event.value for event in events.Scalars("val/CER"))
    if not scores:
        raise ValueError(f"No validation CER events found under {model_dir}")
    return min(scores)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Show the best CER for each model.")
    parser.add_argument("run_dir", nargs="?", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args(argv)
    try:
        tds = best_validation_cer(args.run_dir / "tds_conv_ctc")
        conformer = best_validation_cer(args.run_dir / "conformer_ctc")
    except ValueError as error:
        parser.error(str(error))

    print(f"TDS baseline: {tds:.2f}% best validation CER")
    print(f"Conformer:    {conformer:.2f}% best validation CER")
    print(f"TDS minus Conformer: {tds - conformer:+.2f} percentage points")


if __name__ == "__main__":
    argv = [] if Path(sys.argv[0]).name == "colab_kernel_launcher.py" else None
    main(argv)
