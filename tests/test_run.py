import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import run
from video_indexer import pipeline


@pytest.fixture
def local_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    inputs = tmp_path / "input"
    inputs.mkdir()
    (inputs / "fixture.parquet").touch()
    (tmp_path / "results").mkdir()
    output = Path("results/run.jsonl")
    record = {"video": "fixture.parquet:0", "second": 0, "objects": [], "people": 0}
    detector = Mock(return_value=SimpleNamespace(device="cpu", precision="fp32", frames=1))

    def process(path, stream, *args):
        stream.write(json.dumps(record) + "\n")
        return {"videos": 1, "frames": 1}

    monkeypatch.setattr(run.shutil, "which", lambda name: "/fixture/ffprobe")
    monkeypatch.setattr(pipeline, "Detector", detector)
    monkeypatch.setattr(pipeline, "process_parquet", process)
    argv = ["run.py", "--input", str(inputs), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    return SimpleNamespace(output=output, record=record, detector=detector, argv=argv)


@pytest.mark.parametrize("alias", ["same", "normalized", "symlink"])
def test_profile_cannot_overwrite_results(local_run, tmp_path, capsys, alias):
    if alias == "same":
        profile = local_run.output
    elif alias == "normalized":
        profile = tmp_path / "results/../results/run.jsonl"
    else:
        (tmp_path / "alias").symlink_to(tmp_path / "results", target_is_directory=True)
        profile = tmp_path / "alias/run.jsonl"
    local_run.argv.extend(["--profile", str(profile)])

    with pytest.raises(SystemExit) as error:
        run.main()

    assert error.value.code == 2
    assert "--profile and --output must refer to different files" in capsys.readouterr().err
    local_run.detector.assert_not_called()
    assert not local_run.output.exists()
    assert not profile.exists()


@pytest.mark.parametrize("with_profile", [False, True])
def test_distinct_output_and_profile_preserve_results(local_run, with_profile):
    profile = Path("profiles/timing.json")
    if with_profile:
        local_run.argv.extend(["--profile", str(profile)])

    assert run.main() == 0
    assert json.loads(local_run.output.read_text()) == local_run.record
    local_run.detector.assert_called_once()
    if with_profile:
        assert json.loads(profile.read_text())["inference_frames"] == 1
    else:
        assert not profile.exists()
