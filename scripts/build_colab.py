"""Build a portable setup notebook with only this project's source embedded."""
import argparse
import ast
import base64
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {"cell_type": "code", "metadata": {}, "source": source.splitlines(keepends=True),
            "outputs": [], "execution_count": None}


def source_files(root):
    return ([root / p for p in ("run.py", "prepare.py", "requirements.txt", "requirements-dev.txt", "pytest.ini", "README.md", "ITERATIONS.md")]
            + sorted((root / "video_indexer").glob("*.py"))
            + sorted((root / "tests").glob("*.py"))
            + sorted((root / "scripts").glob("*.py")))


def build_notebook(root, payload=None):
    if payload is None:
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            for path in source_files(root):
                # Fixed metadata makes regeneration independent of the clock and OS.
                member = zipfile.ZipInfo(path.relative_to(root).as_posix())
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                member.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(member, path.read_bytes())
        payload = base64.b64encode(stream.getvalue()).decode()
    cells = [markdown("""# Alethia AI - setup and all-frame baseline

Use the personal account approved for this task. Select **Runtime > Change runtime type > T4 GPU** (or an available NVIDIA GPU). This notebook does not purchase compute.

Run setup and tests first. Setup creates a separate Python 3.11 environment even when the notebook kernel is newer. Real data requires your own FineVideo terms acceptance and a read token entered privately. Study/implementation iterations are described in `ITERATIONS.md`. The assignment write-up must be written without AI.
"""), code("""import platform, shutil, subprocess
from pathlib import Path
print('Python:', platform.python_version())
print('Free disk GiB:', round(shutil.disk_usage('/content').free / 2**30, 1))
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], capture_output=True, text=True)
print(gpu.stdout or gpu.stderr)
assert gpu.returncode == 0, 'Select an NVIDIA GPU runtime before running the dataset.'
"""), code(f"""import base64, io, os, zipfile
project = Path('/content/alethia')
project.mkdir(exist_ok=True)
payload = {payload!r}
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as bundle:
    bundle.extractall(project)
os.chdir(project)
print('Project source ready:', project)
"""), code("""import sys
os.environ['MPLBACKEND'] = 'Agg'
def checked(command):
    result = subprocess.run(command, capture_output=True, text=True)
    print((result.stdout + result.stderr)[-6000:])
    result.check_returncode()

checked([sys.executable, '-m', 'pip', 'install', 'uv==0.9.5'])
python = str(project / '.venv/bin/python')
if not Path(python).exists():
    checked([sys.executable, '-m', 'uv', 'venv', '--python', '3.11', '.venv'])
checked([sys.executable, '-m', 'uv', 'pip', 'install', '--python', python, '-r', 'requirements.txt', '-r', 'requirements-dev.txt'])
opencv_ready = subprocess.run([python, '-c', 'import cv2'], capture_output=True).returncode == 0
if not shutil.which('ffprobe') or not opencv_ready:
    checked(['apt-get', 'update', '-qq'])
    checked(['apt-get', 'install', '-y', '-qq', 'ffmpeg', 'libgl1', 'libglib2.0-0'])
checked([python, '-m', 'pytest', '-q'])
checked([python, 'prepare.py'])
checked([python, 'scripts/capture_hardware.py', '--output', 'artifacts/hardware.json'])
checked([python, 'scripts/gpu_check.py'])
"""), markdown("""## Private authentication and first shard
Accept the dataset terms yourself: https://huggingface.co/datasets/HuggingFaceFV/finevideo

The next cell requests a token only when no valid login exists. A new token stays in the current runtime's environment and is not written into this notebook or a login file. The hidden prompt does not print it. Do not paste a token into source, output, or AI chats.
"""), code("""from getpass import getpass
from huggingface_hub import HfApi
try:
    HfApi().whoami()
    print('Existing Hugging Face login available.')
except Exception:
    token = getpass('Hugging Face read token (hidden): ')
    HfApi(token=token).whoami()
    os.environ['HF_TOKEN'] = token
    del token
dataset_revision = HfApi().dataset_info('HuggingFaceFV/finevideo').sha
print('Pinned dataset revision:', dataset_revision)
subprocess.run([python, 'scripts/download_data.py', '--count', '1', '--revision', dataset_revision], check=True)
subprocess.run([python, 'scripts/make_subset.py', '--source', 'finevideo/data/train-00000-of-01357.parquet', '--output', 'sample', '--rows', '3'], check=True)
"""), markdown("""## Real-data baseline and batch validation
These runs use the same three videos and every frame. Keep both outputs and timing reports. The full 50-shard run remains a separate step.
"""), code("""subprocess.run([python, 'run.py', '--input', 'sample', '--output', 'artifacts/reference.jsonl', '--batch-size', '1', '--precision', 'fp32', '--profile', 'artifacts/reference-profile.json'], check=True)
subprocess.run([python, 'run.py', '--input', 'sample', '--output', 'artifacts/batched.jsonl', '--batch-size', '8', '--precision', 'auto', '--profile', 'artifacts/batched-profile.json'], check=True)
subprocess.run([python, 'scripts/compare_results.py', '--reference', 'artifacts/reference.jsonl', '--candidate', 'artifacts/batched.jsonl'], check=True)
"""), markdown("""## Full run with durable checkpoints
Choose persistent storage before starting. Colab `/content` is temporary. If you decide to mount Google Drive, do so yourself using Colab's normal authorization flow; that grants separate Drive access. Set `checkpoint_dir` to a directory on that storage. The default deliberately fails until you choose it.

The recovery runner uses the validated CUDA FP16/batch-8 configuration. Use the same pinned dataset revision and identical source/configuration when resuming. Each completed video has an atomic, hash-verified checkpoint; an interrupted video is recomputed. Downloads occur one shard at a time. Historical first/full timings must come from actual completed runs; subset estimates are not substitutes. Use `run.py` for the evaluator-equivalent offline processing measurement.
"""), code("""checkpoint_dir = None  # Set a persistent path, e.g. an explicitly authorized mounted Drive folder.
assert checkpoint_dir is not None, 'Choose persistent checkpoint storage first.'
from huggingface_hub import HfApi
if 'dataset_revision' not in globals():
    dataset_revision = HfApi().dataset_info('HuggingFaceFV/finevideo').sha
print('Pinned dataset revision:', dataset_revision)
subprocess.run([python, 'scripts/resumable_run.py', '--checkpoints', str(checkpoint_dir), '--count', '50', '--revision', dataset_revision], check=True)
"""), markdown("""## Preserve evidence
Save hardware metadata, manifests, first/final outputs, and complete AI chats. A subset run is not a completed full run. No full-dataset runtime or accuracy is claimed until measured. Write `WRITEUP.md` independently.
""")]
    for index, cell in enumerate(cells):
        cell['id'] = f'alethia-{index:02d}'
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "colab": {"name": "Alethia_AI_Setup_and_Baseline.ipynb", "provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"}, "accelerator": "GPU"}, "cells": cells}
    return notebook


def check_notebook(root):
    notebook = json.loads((root / "Colab_Setup.ipynb").read_text())
    payloads = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "payload" for target in node.targets
            ):
                payloads.append(ast.literal_eval(node.value))
    if len(payloads) != 1 or not isinstance(payloads[0], str):
        raise ValueError("Expected exactly one embedded source payload")
    payload = payloads[0]
    expected = {path.relative_to(root).as_posix(): path.read_bytes() for path in source_files(root)}
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload, validate=True))) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Embedded ZIP contains duplicate paths")
        missing = sorted(expected.keys() - set(names))
        extra = sorted(set(names) - expected.keys())
        changed = sorted(name for name in expected.keys() & set(names)
                         if archive.read(name) != expected[name])
        if missing or extra or changed:
            raise ValueError(f"Embedded source differs: missing={missing}, extra={extra}, changed={changed}")
    # Reuse the saved ZIP representation so compression-library differences and
    # ZIP timestamps cannot cause a false failure on a different host.
    if notebook != build_notebook(root, payload=payload):
        raise ValueError("Notebook cells, metadata, or saved execution state differ from the generator")
    return len(expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check source and notebook cells without writing files")
    args = parser.parse_args(argv)
    if args.check:
        try:
            count = check_notebook(ROOT)
        except (OSError, ValueError, KeyError, TypeError, SyntaxError, zipfile.BadZipFile) as exc:
            print(f"Colab notebook check failed: {exc}", file=sys.stderr)
            print("Regenerate with: python scripts/build_colab.py", file=sys.stderr)
            return 1
        print(f"Colab notebook matches the generator and all {count} embedded source files")
    else:
        notebook = build_notebook(ROOT)
        output = ROOT / "Colab_Setup.ipynb"
        output.write_text(json.dumps(notebook, indent=1) + "\n")
        print(f"Created {output} with {len(notebook['cells'])} cells; embedded {len(source_files(ROOT))} source files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
