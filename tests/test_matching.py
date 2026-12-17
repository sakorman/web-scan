import json
import sys
from types import SimpleNamespace

import pytest

from contextlib import nullcontext

from webscan.reconstruction import (
    _extract_features_isolated,
    _map_scene,
    _polish_global_bundle,
    _run_extract_features,
    extract_threads,
    match_images,
    match_map_threads,
)


class Options:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def fake_pycolmap(calls):
    return SimpleNamespace(
        Device=SimpleNamespace(cpu="cpu"),
        SequentialPairingOptions=Options,
        match_exhaustive=lambda **kwargs: calls.append(("exhaustive", kwargs)),
        match_sequential=lambda **kwargs: calls.append(("sequential", kwargs)),
    )


def test_exhaustive_matching_keeps_project_verification_settings(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "pycolmap", fake_pycolmap(calls))
    assert match_images("database.db") == {"mode": "exhaustive", "ransac_seed": 42}
    name, args = calls.pop()
    assert name == "exhaustive"
    assert args["matching_options"] == {
        "num_threads": match_map_threads(),
        "guided_matching": True,
    }
    assert args["verification_options"] == {"ransac": {"random_seed": 42}}


def test_sequential_matching_uses_bounded_ordered_pairing(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "pycolmap", fake_pycolmap(calls))
    result = match_images("database.db", mode="sequential", sequential_overlap=7)
    name, args = calls.pop()
    assert name == "sequential"
    assert args["pairing_options"].kwargs == {
        "overlap": 7,
        "quadratic_overlap": True,
        "loop_detection": False,
        "num_threads": match_map_threads(),
    }
    assert result == {
        "mode": "sequential",
        "overlap": 7,
        "quadratic_overlap": True,
        "loop_detection": False,
        "ransac_seed": 42,
    }


@pytest.mark.parametrize("mode, overlap", [("other", 10), ("sequential", 0), ("sequential", 51)])
def test_matching_mode_rejects_unsupported_or_unbounded_values_before_native_import(
    monkeypatch, mode, overlap
):
    monkeypatch.setitem(sys.modules, "pycolmap", None)
    with pytest.raises(ValueError):
        match_images("database.db", mode=mode, sequential_overlap=overlap)


@pytest.mark.parametrize("cpus, expected", [(None, 4), (2, 4), (4, 4), (8, 8), (10, 8), (16, 8)])
def test_match_map_threads_bounds_concurrency(monkeypatch, cpus, expected):
    monkeypatch.setattr("webscan.reconstruction.os.cpu_count", lambda: cpus)
    assert match_map_threads() == expected


@pytest.mark.parametrize("cpus, expected", [(None, 4), (2, 4), (4, 4), (6, 6), (10, 6), (16, 6)])
def test_extract_threads_bounds_concurrency(monkeypatch, cpus, expected):
    monkeypatch.setattr("webscan.reconstruction.os.cpu_count", lambda: cpus)
    assert extract_threads() == expected


def test_run_extract_features_passes_bounded_threads_and_sift_budget(monkeypatch, tmp_path):
    extract_calls = []
    fake_colmap = SimpleNamespace(
        CameraMode=SimpleNamespace(AUTO="auto", SINGLE="single"),
        Device=SimpleNamespace(cpu="cpu"),
        extract_features=lambda **kwargs: extract_calls.append(kwargs),
    )
    monkeypatch.setitem(sys.modules, "pycolmap", fake_colmap)
    monkeypatch.setattr("webscan.reconstruction.os.cpu_count", lambda: 10)
    db = tmp_path / "database.db"
    _run_extract_features(db, tmp_path / "images", "auto", ["a.jpg", "b.jpg"])
    assert extract_calls[0]["database_path"] == db
    assert extract_calls[0]["image_names"] == ["a.jpg", "b.jpg"]
    assert extract_calls[0]["camera_mode"] == "auto"
    assert extract_calls[0]["extraction_options"] == {
        "max_image_size": 1600,
        "sift": {"max_num_features": 8192},
        "num_threads": 6,
    }


def test_extract_features_isolated_cleans_temp_names_and_surfaces_failures(monkeypatch, tmp_path):
    seen_commands = []
    db = tmp_path / "database.db"
    images = tmp_path / "images"

    def fake_run(cmd, **_kw):
        seen_commands.append(cmd)
        names_path = cmd[cmd.index("--image-names") + 1]
        assert json.loads(open(names_path).read()) == ["a.jpg", "b.jpg"]
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("webscan.reconstruction.subprocess.run", fake_run)
    monkeypatch.setattr("webscan.reconstruction.os.cpu_count", lambda: 10)
    _extract_features_isolated(db, images, "auto", ["a.jpg", "b.jpg"])
    assert seen_commands[0][1:3] == ["-m", "webscan.reconstruction"]
    assert seen_commands[0][seen_commands[0].index("--num-threads") + 1] == "6"
    assert not (tmp_path / "extract-names.json").exists()

    def failing_run(*_a, **_kw):
        return SimpleNamespace(returncode=2, stdout="", stderr="sift failed")

    monkeypatch.setattr("webscan.reconstruction.subprocess.run", failing_run)
    with pytest.raises(RuntimeError, match="sift failed"):
        _extract_features_isolated(db, images, "auto", ["a.jpg"])
    assert not (tmp_path / "extract-names.json").exists()


def test_map_scene_isolates_extract_and_scales_match_map_threads(monkeypatch, tmp_path):
    extract_calls = []
    match_calls = []
    map_calls = []
    fake_colmap = SimpleNamespace(
        CameraMode=SimpleNamespace(AUTO="auto", SINGLE="single"),
        Device=SimpleNamespace(cpu="cpu"),
        Database=SimpleNamespace(open=lambda *_a, **_kw: nullcontext()),
        import_images=lambda **_kw: None,
        match_exhaustive=lambda **kwargs: match_calls.append(kwargs),
        incremental_mapping=lambda **kwargs: (map_calls.append(kwargs), {})[1],
    )
    monkeypatch.setitem(sys.modules, "pycolmap", fake_colmap)
    monkeypatch.setattr("webscan.reconstruction.os.cpu_count", lambda: 10)
    monkeypatch.setattr(
        "webscan.reconstruction._extract_features_isolated",
        lambda db, images, mode, names: extract_calls.append((db, images, mode, names)),
    )
    _map_scene(
        tmp_path,
        tmp_path / "work",
        lambda *_a: None,
        ["a.jpg", "b.jpg", "c.jpg"],
        camera_mode="auto",
        matching_mode="exhaustive",
        sequential_overlap=10,
    )
    assert extract_calls == [(tmp_path / "work" / "database.db", tmp_path, "auto", ["a.jpg", "b.jpg", "c.jpg"])]
    assert match_calls[0]["matching_options"]["num_threads"] == 8
    assert map_calls[0]["options"] == {
        "num_threads": 8,
        "min_model_size": 3,
        "ba_min_num_residuals_for_cpu_multi_threading": 10000,
        "ba_global_function_tolerance": 5e-5,
    }


def test_polish_global_bundle_runs_tight_convergence_with_bounded_threads(monkeypatch):
    calls = []

    class FakeBAOptions:
        def __init__(self):
            self.print_summary = True
            self.min_num_residuals_for_cpu_multi_threading = 50000
            self.solver_options = SimpleNamespace(
                function_tolerance=1e-4,
                max_num_iterations=100,
                num_threads=-1,
            )

    fake_colmap = SimpleNamespace(
        BundleAdjustmentOptions=FakeBAOptions,
        bundle_adjustment=lambda recon, opts: calls.append((recon, opts)),
    )
    monkeypatch.setitem(sys.modules, "pycolmap", fake_colmap)
    monkeypatch.setattr("webscan.reconstruction.os.cpu_count", lambda: 10)
    sentinel = object()
    _polish_global_bundle(sentinel)
    assert len(calls) == 1
    recon, opts = calls[0]
    assert recon is sentinel
    assert opts.print_summary is False
    assert opts.min_num_residuals_for_cpu_multi_threading == 10000
    assert opts.solver_options.function_tolerance == 0.0
    assert opts.solver_options.max_num_iterations == 50
    assert opts.solver_options.num_threads == 8
