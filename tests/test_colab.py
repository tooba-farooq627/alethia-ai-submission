import json

import pytest

from scripts import build_colab


@pytest.fixture
def project(tmp_path, monkeypatch):
    for name in ("run.py", "prepare.py", "requirements.txt", "requirements-dev.txt",
                 "pytest.ini", "README.md", "ITERATIONS.md", "video_indexer/pipeline.py",
                 "tests/test_example.py", "scripts/build_colab.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# fixture {name}\n")
    monkeypatch.setattr(build_colab, "ROOT", tmp_path)
    assert build_colab.main([]) == 0
    return tmp_path


def test_check_is_read_only_and_regeneration_is_reproducible(project):
    path = project / "Colab_Setup.ipynb"
    original = path.read_bytes()
    modified = path.stat().st_mtime_ns
    assert build_colab.main(["--check"]) == 0
    assert path.stat().st_mtime_ns == modified
    assert path.read_bytes() == original
    assert build_colab.main([]) == 0
    assert path.read_bytes() == original


@pytest.mark.parametrize("change", ["modify", "add", "remove"])
def test_check_rejects_stale_source_and_regeneration_repairs_it(project, capsys, change):
    path = project / "video_indexer/pipeline.py"
    if change == "modify":
        path.write_text("# changed source\n")
    elif change == "add":
        (project / "scripts/new_script.py").write_text("# new script\n")
    else:
        path.unlink()
    notebook = project / "Colab_Setup.ipynb"
    original = notebook.read_bytes()
    assert build_colab.main(["--check"]) == 1
    assert "Embedded source differs" in capsys.readouterr().err
    assert notebook.read_bytes() == original
    assert build_colab.main([]) == 0
    assert build_colab.main(["--check"]) == 0


@pytest.mark.parametrize("change", ["cell", "outputs", "missing", "corrupt_payload"])
def test_check_rejects_invalid_or_edited_notebook(project, capsys, change):
    path = project / "Colab_Setup.ipynb"
    notebook = json.loads(path.read_text())
    if change == "cell":
        notebook["cells"][0]["source"] = ["Outdated setup instructions\n"]
    elif change == "outputs":
        notebook["cells"][1]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": "saved output"}]
    elif change == "missing":
        path.unlink()
    else:
        notebook["cells"][2]["source"] = ["payload = 'invalid base64'\n"]
    if change != "missing":
        path.write_text(json.dumps(notebook))
    assert build_colab.main(["--check"]) == 1
    assert "Regenerate with: python scripts/build_colab.py" in capsys.readouterr().err
