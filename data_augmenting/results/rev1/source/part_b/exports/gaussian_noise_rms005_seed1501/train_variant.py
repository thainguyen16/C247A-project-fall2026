
"""Train/evaluate the original repository model on one exported dataset."""
import argparse
import ast
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--seed', type=int, default=1501)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--accelerator', default='gpu')
    parser.add_argument('--phase', choices=['train', 'test'], default='train')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--data-root', type=Path,
                        help='Optional override, e.g. the native dataset for a control run.')
    parser.add_argument('--label', default=None)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    variant = Path(__file__).resolve().parent
    if not (variant / 'COMPLETE.json').is_file():
        parser.error('Dataset is incomplete: COMPLETE.json is missing.')
    repo = args.repo.expanduser().resolve()
    if not (repo / 'config/base.yaml').is_file():
        parser.error('--repo must contain config/base.yaml and emg2qwerty/train.py.')
    if args.epochs < 1 or args.num_workers < 0:
        parser.error('Epochs must be positive and worker count nonnegative.')
    if args.phase == 'test' and args.checkpoint is None:
        parser.error('--checkpoint is required for final testing.')
    manifest = json.loads((variant / 'manifest.json').read_text())
    data_root = (args.data_root or variant / 'data').expanduser().resolve()
    for relative, expected in manifest['repository_config_sha256'].items():
        import hashlib
        file = repo / relative
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            parser.error(f'Repository config differs from the export: {relative}. '
                         'Use the same repository configuration for controlled comparisons.')
    for sessions in manifest['splits'].values():
        for filename in sessions:
            if not (data_root / filename).is_file():
                parser.error(f'Missing session: {data_root / filename}')
    label = args.label or (variant.name if args.data_root is None else 'data_root_override')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', label):
        parser.error('--label may contain only letters, digits, underscores, dots and hyphens.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run_dir = variant / 'runs' / f'{label}_{args.phase}_seed{args.seed}_{stamp}'
    # JSON string quoting is for Hydra's override grammar; no shell is used.
    quoted = lambda value: json.dumps(str(value))
    command = [
        sys.executable, '-m', 'emg2qwerty.train', 'user=single_user',
        f'dataset.root={quoted(data_root)}', f'seed={args.seed}',
        f'num_workers={args.num_workers}',
        f'trainer.accelerator={args.accelerator}', 'trainer.devices=1',
        f'trainer.max_epochs={args.epochs}', f'hydra.run.dir={quoted(run_dir)}',
        '+trainer.limit_test_batches=0' if args.phase == 'train'
        else '+trainer.limit_test_batches=1.0',
    ]
    if args.phase == 'test':
        checkpoint = args.checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            parser.error(f'Checkpoint does not exist: {checkpoint}')
        command += ['train=False', f'checkpoint={quoted(checkpoint)}']
    print('Repository:', repo, '\nDataset:', data_root, '\nOutput:', run_dir)
    print('Arguments:', json.dumps(command, indent=2))
    if args.dry_run:
        return
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
    with (run_dir / 'console.log').open('w') as log:
        process = subprocess.Popen(command, cwd=repo, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            return_code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise
    if return_code:
        raise SystemExit(f'Training/evaluation exited with {return_code}; see {run_dir / "console.log"}')
    contents = (run_dir / 'console.log').read_text()
    start = contents.rfind("{'val_metrics':")
    if start >= 0:
        try:
            results = ast.literal_eval(contents[start:].strip())
        except (ValueError, SyntaxError):
            print('Could not parse final results automatically; consult console.log.')
        else:
            report = {'dataset_label': label, 'phase': args.phase, 'seed': args.seed,
                      'epochs': args.epochs, 'results': results}
            (run_dir / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
            print('Saved metrics:', run_dir / 'results.json')
    print('Run finished. Validation selects policies; enable final testing only after selection.')


if __name__ == '__main__':
    main()
