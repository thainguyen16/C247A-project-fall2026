import argparse
from collections import Counter
from pathlib import Path

import Levenshtein
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset, DataLoader

from emg2qwerty.data import EMGSessionData, LabelData, WindowedEMGDataset
from emg2qwerty.decoder import CTCGreedyDecoder
from emg2qwerty.lightning import ConformerCTCModule
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.transforms import Compose


PROJECT_DIR = Path(__file__).resolve().parents[1]


def best_checkpoint(run_dir):
    paths = sorted(path for path in (run_dir / "checkpoints").glob("*.ckpt")
                   if path.name != "last.ckpt")
    if len(paths) != 1:
        raise ValueError(f"Expected one best checkpoint under {run_dir}, found {len(paths)}.")
    return paths[0]


def make_decoders(lm_path):
    if not lm_path.is_file() or lm_path.stat().st_size < 1024:
        raise ValueError(f"The KenLM binary is missing or a Git LFS pointer: {lm_path}")
    beam = OmegaConf.load(PROJECT_DIR / "config/decoder/ctc_beam.yaml").decoder
    beam.lm_path = str(lm_path)
    return {
        "Greedy": CTCGreedyDecoder(),
        "Beam without LM": instantiate(beam, lm_path=None),
        "Beam with LM": instantiate(beam),
    }


def decode(decoder, emissions):
    decoder.reset()
    return decoder.decode(emissions, timestamps=np.arange(len(emissions)))


@torch.inference_mode()
def compare_decoders(model, loader, decoders, device):
    metrics = {name: CharacterErrorRates() for name in decoders}
    substitutions = Counter()
    for batch_index, batch in enumerate(loader, start=1):
        lengths = batch["input_lengths"]
        emissions = model(batch["inputs"].to(device), lengths.to(device)).float().cpu().numpy()
        for n, length in enumerate(lengths.tolist()):
            target = LabelData.from_labels(batch["targets"][: batch["target_lengths"][n], n].numpy())
            for name, decoder in decoders.items():
                prediction = decode(decoder, emissions[:length, n])
                metrics[name].update(prediction, target)
                if name == "Greedy":
                    substitutions.update(
                        (target.text[j], prediction.text[i])
                        for op, i, j in Levenshtein.editops(prediction.text, target.text)
                        if op == "replace"
                    )
        if batch_index % 10 == 0 or batch_index == len(loader):
            print(f"Decoded {batch_index}/{len(loader)} validation batches", flush=True)
    return {name: scorer.compute() for name, scorer in metrics.items()}, substitutions


@torch.inference_mode()
def stitch_emissions(model, session, transform, *, core, context, n_fft, hop, device, output_trim=0):
    num_frames = (len(session) - n_fft) // hop + 1
    num_outputs = num_frames - output_trim
    if num_outputs < 1:
        raise ValueError("Session is too short for the spectrogram and model receptive field.")

    kept = []
    for start in range(0, num_outputs, core):
        stop = min(start + core, num_outputs)
        left = max(0, start - context)
        right = min(num_outputs, stop + context)
        input_end = right + output_trim
        raw = session[left * hop : (input_end - 1) * hop + n_fft]
        features = transform(raw)
        if len(features) != input_end - left:
            raise ValueError("Window stitching requires uncentered spectrogram frames.")
        lengths = torch.tensor([len(features)], dtype=torch.int32, device=device)
        emissions = model(features.unsqueeze(1).to(device), lengths)
        if len(emissions) != right - left:
            raise ValueError("Unexpected number of emission frames while stitching.")
        kept.append(emissions[start - left : stop - left, 0].float().cpu())
    return torch.cat(kept).numpy()


def overlap_layout(config):
    n_fft = config.logspec.n_fft
    hop = config.logspec.hop_length
    window = (config.datamodule.window_length - n_fft) // hop + 1
    context = min(32, window // 4)
    if context < 1:
        raise ValueError("The saved training window is too short to test overlap.")
    return window - 2 * context, context


def compare_overlap(model, paths, transform, config, device):
    core, context = overlap_layout(config)
    n_fft = config.logspec.n_fft
    hop = config.logspec.hop_length
    decoder = CTCGreedyDecoder()
    metrics = {name: CharacterErrorRates() for name in ("No overlap", "With overlap")}
    for path in paths:
        print(f"Comparing overlap on {path.name}", flush=True)
        with EMGSessionData(path) as session:
            time = session.TIMESTAMPS
            target = session.ground_truth(session[0][time], session[-1][time])
            for name, extra in (("No overlap", 0), ("With overlap", context)):
                emissions = stitch_emissions(
                    model, session, transform, core=core, context=extra,
                    n_fft=n_fft, hop=hop, device=device,
                )
                metrics[name].update(decode(decoder, emissions), target)
    return {name: scorer.compute() for name, scorer in metrics.items()}, core, context, hop


def cer_table(results):
    rows = ["| Setting | CER (%) | Insertions (%) | Deletions (%) | Substitutions (%) |",
            "|---|---:|---:|---:|---:|"]
    for name, scores in results.items():
        values = " | ".join(f"{scores[metric]:.2f}" for metric in ("CER", "IER", "DER", "SER"))
        rows.append(f"| {name} | {values} |")
    return "\n".join(rows)


def write_report(path, checkpoint, decoder_results, substitutions, overlap_results):
    overlap, core, context, hop = overlap_results
    rows = [
        "## Saved Conformer checkpoint experiments\n",
        f"Checkpoint: `{checkpoint.name}`. All results below are on validation data.\n",
        "### Decoder comparison on the original validation windows\n",
        cer_table(decoder_results),
        "\n### Most frequent greedy substitutions\n",
        "| Expected | Predicted | Count |", "|---|---|---:|",
    ]
    for (expected, predicted), count in substitutions.most_common(15):
        expected, predicted = (repr(char).replace("|", r"\|") for char in (expected, predicted))
        rows.append(f"| {expected} | {predicted} | {count} |")
    if not substitutions:
        rows.append("| None | | 0 |")
    rows.extend([
        "\n### Full-session validation with and without overlap\n",
        f"Both runs used {core} retained frames per chunk (hop {hop} raw samples). "
        f"Overlap adds up to {context} context frames on each side. We concatenated "
        "the retained scores before greedy decoding and scored against the full session.\n",
        cer_table(overlap),
    ])
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Analyze a trained Conformer on validation data.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()

    config = OmegaConf.load(args.run_dir / "hydra_configs/config.yaml")
    try:
        checkpoint = args.checkpoint or best_checkpoint(args.run_dir)
        decoders = make_decoders(PROJECT_DIR / "models/lm/wikitext-103-6gram-charlm.bin")
    except ValueError as error:
        parser.error(str(error))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConformerCTCModule.load_from_checkpoint(
        str(checkpoint), map_location="cpu", optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler, decoder=config.decoder,
    ).to(device).eval()

    transform = Compose([instantiate(spec) for spec in config.transforms.val])
    paths = [args.data_dir / f"{entry.session}.hdf5" for entry in config.dataset.val]
    dataset = ConcatDataset([
        WindowedEMGDataset(path, transform=transform, window_length=config.datamodule.window_length,
                           padding=tuple(config.datamodule.padding))
        for path in paths
    ])
    loader = DataLoader(dataset, batch_size=config.batch_size, collate_fn=WindowedEMGDataset.collate)
    print(f"Comparing decoders on {len(dataset)} validation windows. Beam search runs on CPU.", flush=True)
    decoder_results, substitutions = compare_decoders(model, loader, decoders, device)
    overlap_results = compare_overlap(model, paths, transform, config, device)
    write_report(args.report, checkpoint, decoder_results, substitutions, overlap_results)
    print(f"Saved checkpoint analysis to {args.report}", flush=True)


if __name__ == "__main__":
    main()
