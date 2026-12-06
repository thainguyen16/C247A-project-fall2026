"""Exercise the self-contained notebook without GPU training or full exports."""

import ast
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
import zipfile

import h5py
import numpy as np
import pytest
import yaml


PROJECT = Path(__file__).resolve().parents[2]
NOTEBOOK = PROJECT / "data_augmenting/data_processing_rev2.ipynb"


@pytest.fixture
def scope():
    notebook = json.loads(NOTEBOOK.read_text())
    namespace = dict(
        np=np, h5py=h5py, hashlib=hashlib, json=json, math=math, Path=Path,
        shutil=shutil, os=os, time=time, datetime=datetime, timezone=timezone,
        zipfile=zipfile, PROJECT_DIR=PROJECT, TRAIN_EPOCHS=40, SEED=1501,
        CHUNK_ROWS=31, CREATE_ZIPS=False, yaml=yaml,
    )
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith(("EMG_FIELDS =", "PARTNER_RUNNER_SOURCE =", "def partner_readme")):
            exec(compile(source, str(NOTEBOOK), "exec"), namespace)
        if source.startswith("SOURCE_DATA_DIR ="):
            assignment = next(n for n in ast.parse(source).body
                              if isinstance(n, ast.Assign)
                              and any(isinstance(t, ast.Name) and t.id == "POLICIES"
                                      for t in n.targets))
            namespace["POLICIES"] = ast.literal_eval(assignment.value)
    return namespace


@pytest.fixture
def source(tmp_path):
    native = tmp_path / "native"
    native.mkdir()
    path = native / "synthetic.hdf5"
    dtype = np.dtype([("emg_right", "<f4", (16,)), ("time", "<f8"),
                      ("emg_left", "<f4", (16,))])
    values = np.zeros(1025, dtype=dtype)
    generator = np.random.default_rng(123)
    scale = (0.1 + np.arange(len(values)) // 128)[:, None]
    for field in ("emg_left", "emg_right"):
        values[field] = generator.normal(size=(len(values), 16)) * scale
    values["time"] = 1000 + np.arange(len(values)) / 2000
    with h5py.File(path, "x") as handle:
        group = handle.create_group("emg2qwerty")
        group.create_dataset("timeseries", data=values)
        group.attrs.update(user="89335547", condition="on_keyboard",
                           session_name="synthetic", keystrokes='[{"key":"a"}]',
                           prompts='["unchanged"]')
    return path


def small_policy(scope, index=0):
    return dict(scope["POLICIES"][index], block_rows=128, fade_rows=8)


def test_same_sparse_selection_in_both_methods(scope):
    plans = [scope["choose_blocks"](1025, small_policy(scope, i), 1501, "session.hdf5")
             for i in range(2)]
    assert plans[0] == plans[1]
    assert len(plans[0]) == 2
    assert len(set(plans[0])) == 2


@pytest.mark.parametrize("index", [0, 1])
def test_export_preserves_sources_clean_blocks_and_labels(scope, source, tmp_path, index):
    before = scope["sha256_file"](source)
    policy = small_policy(scope, index)
    target = tmp_path / "output" / "variant.hdf5"
    report = scope["export_session"](source, target, policy, 1501, 31)
    assert scope["sha256_file"](source) == before
    assert not os.path.samefile(source, target)
    plan = report["augmentation"]["selected_block_indices"]
    assert report["augmentation"]["clean_blocks"] == 7
    with h5py.File(source, "r") as original, h5py.File(target, "r") as exported:
        scope["assert_same_layout_and_metadata"](original, exported)
        a, b = original[scope["TIMESERIES"]][:], exported[scope["TIMESERIES"]][:]
    np.testing.assert_array_equal(a["time"], b["time"])
    for block_index in range(9):
        begin = block_index * 128
        av, bv = a[begin:begin + 128], b[begin:begin + 128]
        if block_index not in plan:
            np.testing.assert_array_equal(av, bv)
        else:
            np.testing.assert_array_equal(av[[0, -1]], bv[[0, -1]])
    assert report["changed_emg_values"] > 0


def test_noise_uses_local_channel_rms_instead_of_session_rms(scope, source, tmp_path):
    policy = small_policy(scope, 1)
    report = scope["export_session"](source, tmp_path / "out.hdf5", policy, 1501, 31)
    with h5py.File(source, "r") as handle:
        all_values = handle[scope["TIMESERIES"]][:]
    for key, parameters in report["augmentation"]["parameters_by_block"].items():
        index = int(key)
        block = all_values[index * 128:(index + 1) * 128]
        for field in scope["EMG_FIELDS"]:
            local = np.sqrt(np.square(block[field].astype(np.float64)).mean(axis=0))
            np.testing.assert_allclose(parameters[field], local * .01, rtol=1e-12)


@pytest.mark.parametrize("index", [0, 1])
def test_repeatable_with_different_verification_chunk_sizes(scope, source, tmp_path, index):
    policy = small_policy(scope, index)
    a, b = tmp_path / "a.hdf5", tmp_path / "b.hdf5"
    scope["export_session"](source, a, policy, 1501, 31)
    scope["export_session"](source, b, policy, 1501, 47)
    with h5py.File(a, "r") as left, h5py.File(b, "r") as right:
        np.testing.assert_array_equal(left[scope["TIMESERIES"]][:],
                                      right[scope["TIMESERIES"]][:])


def test_unchanged_evaluation_copy_and_overwrite_protection(scope, source, tmp_path):
    copied = tmp_path / "evaluation.hdf5"
    before = scope["sha256_file"](source)
    scope["export_session"](source, copied, None, 1501, 31)
    assert scope["sha256_file"](copied) == before
    with pytest.raises(FileExistsError):
        scope["export_session"](source, copied, None, 1501, 31)
    with pytest.raises(ValueError):
        scope["export_session"](source, source.parent / "forbidden.hdf5", None, 1501, 31)
    for bad in (source.parent, source.parent / "nested", tmp_path):
        with pytest.raises(ValueError):
            scope["ensure_separate_roots"](source.parent, bad)
    assert scope["sha256_file"](source) == before


def test_complete_miniature_datasets_zip_and_partner_commands(scope, source, tmp_path):
    split = yaml.safe_load((PROJECT / "config/user/single_user.yaml").read_text())
    splits = {phase: [str(row["session"]) + ".hdf5" for row in split["dataset"][phase]]
              for phase in ("train", "val", "test")}
    fixture = tmp_path / "fixtures"
    fixture.mkdir()
    for filenames in splits.values():
        for filename in filenames:
            shutil.copyfile(source, fixture / filename)
    scope.update(SOURCE_DATA_DIR=fixture, OUTPUT_ROOT=tmp_path / "exports",
                 BATCH_ID="miniature", SPLITS=splits,
                 POLICIES=[small_policy(scope, i) for i in range(2)])
    with contextlib.redirect_stdout(io.StringIO()):
        directories = scope["export_selected_datasets"]()
        archives = [scope["zip_variant"](directory) for directory in directories]
    assert len(directories) == 2
    for directory, archive in zip(directories, archives):
        assert (directory / "COMPLETE.json").is_file()
        assert len(list((directory / "data").glob("*.hdf5"))) == 18
        with zipfile.ZipFile(archive) as zipped:
            assert zipped.testzip() is None and len(zipped.namelist()) == 25
        args = [sys.executable, str(directory / "train_variant.py"), "--repo",
                str(PROJECT), "--dry-run"]
        dry = subprocess.run(args, text=True, capture_output=True, check=True)
        command = json.loads(dry.stdout.split("Arguments:", 1)[1])
        assert "trainer.max_epochs=40" in command
        assert "+trainer.limit_test_batches=0" in command
        assert not (directory / "runs").exists()
        # A mismatched manifest is rejected before a training process is created.
        manifest = directory / "manifest.json"
        manifest.write_text(manifest.read_text() + " ")
        bad = subprocess.run(args, text=True, capture_output=True)
        assert bad.returncode != 0 and "checksum failed" in bad.stderr
        assert not (directory / "runs").exists()


def test_original_loader_reads_real_exported_excerpt(scope, tmp_path):
    files = list((PROJECT / "data").glob("*.hdf5"))
    if not files:
        pytest.skip("Native data unavailable; synthetic integrity checks still run.")
    from emg2qwerty.data import EMGSessionData, WindowedEMGDataset
    from emg2qwerty.transforms import Compose, LogSpectrogram, ToTensor

    native = tmp_path / "native"
    native.mkdir()
    fixture = native / files[0].name
    with h5py.File(files[0], "r") as original, h5py.File(fixture, "x") as copied:
        source = original["emg2qwerty"]
        target = copied.create_group("emg2qwerty")
        for name, value in source.attrs.items():
            target.attrs[name] = value
        target.create_dataset("timeseries", data=source["timeseries"][:40_000])
    for index in range(2):
        target = tmp_path / f"method{index}.hdf5"
        scope["export_session"](fixture, target, scope["POLICIES"][index], 1501, 4096)
        with EMGSessionData(target) as session:
            assert len(session) == 40_000 and str(session.user) == "89335547"
        dataset = WindowedEMGDataset(
            target, window_length=8000, padding=(1800, 200), jitter=False,
            transform=Compose([ToTensor(), LogSpectrogram()]))
        inputs, targets = dataset[0]
        assert tuple(inputs.shape[1:]) == (2, 16, 33)
        assert targets.ndim == 1
        dataset.session._file.close()
