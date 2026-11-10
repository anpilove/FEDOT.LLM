"""The full library is published once; Evolve remains an internal module."""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from fedotllm.agents.evolve.execution.guard import repo_root


def make_release(tmp_path, *, unsafe=False, corrupt=False, revision=""):
    files = {
        "fedotllm/agents/evolve/controller/__init__.py": ("# controller" + revision + "\n").encode(),
        "fedotllm/web/style.css": b"body {color: red}\n",
        "README.md": b"# FEDOT.LLM\n",
        "pyproject.toml": b'[project]\nname = "fedotllm"\nversion = "0.1.0"\n',
        "LICENSE": b"BSD-3-Clause\n",
        "tests/unit/test_example.py": b"def test_example(): assert True\n",
    }
    digest = hashlib.sha256()
    controller_digest = hashlib.sha256()
    for name, data in sorted(files.items()):
        digest.update(name.encode() + b"\0" + data)
        if name.startswith("fedotllm/") and Path(name).suffix in {".py", ".json", ".yaml", ".yml"}:
            controller_digest.update(name.removeprefix("fedotllm/").encode() + data)
    version = digest.hexdigest()
    manifest = {"name": "FEDOT.LLM", "library_sha256": version,
                "controller_sha256": controller_digest.hexdigest(),
                "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
    archive = tmp_path / "fedotllm.tar.gz"
    if corrupt:
        files["fedotllm/web/style.css"] = b"unexpected content\n"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in (files | {"release.json": json.dumps(manifest).encode()}).items():
            item = tarfile.TarInfo(name)
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
        if unsafe:
            item = tarfile.TarInfo("../escaped")
            item.size = 1
            tar.addfile(item, io.BytesIO(b"x"))
    return archive, version


def install_args(tmp_path, archive, version):
    return [sys.executable, "-I", "-B", str(repo_root() / "fedotllm/deployment/install.py"),
            "--root", str(tmp_path / "FEDOT.LLM"), "--archive", str(archive),
            "--archive-sha256", hashlib.sha256(archive.read_bytes()).hexdigest(),
            "--library-sha256", version]


def test_build_includes_library_assets_and_metadata_without_runtime_data(tmp_path):
    source = tmp_path / "source"
    content = {"fedotllm/__init__.py": "", "fedotllm/web/style.css": "body {}",
               "fedotllm/web/.streamlit/config.toml": "[theme]\nprimaryColor='#4C7DE7'\n",
               "fedotllm/web/static/logo.png": "image fixture", "fedotllm/configs/default.yaml": "key: value",
               "fedotllm/cache/runtime.json": "PRIVATE", "fedotllm/.env": "PRIVATE",
               "datasets/train.csv": "PRIVATE", "research/run/results.json": "PRIVATE",
               "research/evolve/scripts/mlflow_quality_sync.py": "VERSION = 1\n",
               "tests/unit/test_example.py": "def test_example(): assert True\n",
               "README.md": "# FEDOT.LLM\n", "pyproject.toml": '[project]\nname="fedotllm"\n',
               "LICENSE": "BSD-3-Clause\n"}
    for name, data in content.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)
    result = subprocess.run([sys.executable, "-B", "-m", "fedotllm.deployment.build_release",
                             "--source", str(source), "--output", str(tmp_path / "releases")],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    build = json.loads(result.stdout)
    with tarfile.open(build["archive"]) as tar:
        names = set(tar.getnames())
        assert {"fedotllm/web/style.css", "fedotllm/web/static/logo.png", "fedotllm/configs/default.yaml",
                "fedotllm/web/.streamlit/config.toml",
                "tests/unit/test_example.py", "research/evolve/scripts/mlflow_quality_sync.py",
                "pyproject.toml", "README.md", "LICENSE"} <= names
        assert not any("PRIVATE" in tar.extractfile(name).read().decode(errors="replace") for name in names)


def test_default_install_is_readonly(tmp_path):
    archive, version = make_release(tmp_path)
    result = subprocess.run(install_args(tmp_path, archive, version), capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["result"] == "checked"
    assert not (tmp_path / "FEDOT.LLM").exists()


def _two_releases(tmp_path):
    old_delivery = tmp_path / "old"
    old_delivery.mkdir()
    old_archive, old_sha = make_release(old_delivery)
    old_args = install_args(tmp_path, old_archive, old_sha)
    result = subprocess.run([*old_args, "--mode", "install"], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    new_delivery = tmp_path / "new"
    new_delivery.mkdir()
    new_archive, new_sha = make_release(new_delivery, revision=" improved")
    new_args = [*install_args(tmp_path, new_archive, new_sha),
                "--expected-current-library-sha256", old_sha]
    return tmp_path / "FEDOT.LLM", old_sha, new_sha, new_args


def test_stage_checks_without_changes_then_installs_new_release_without_switching_current(tmp_path):
    root, old_sha, new_sha, args = _two_releases(tmp_path)
    old_files = {p.relative_to(root):p.read_bytes() for p in (root / "releases" / old_sha).rglob("*") if p.is_file()}
    checked = subprocess.run(args, capture_output=True, text=True, timeout=15)
    assert checked.returncode == 0, checked.stderr
    assert not (root / "releases" / new_sha).exists()
    staged = subprocess.run([*args, "--mode", "stage"], capture_output=True, text=True, timeout=15)
    assert staged.returncode == 0, staged.stderr
    assert json.loads(staged.stdout)["result"] == "staged"
    assert (root / "current").resolve() == root / "releases" / old_sha / "library"
    assert (root / "releases" / new_sha / "library/fedotllm").is_dir()
    assert all((root / path).read_bytes() == value for path, value in old_files.items())
    verified = subprocess.run([*args, "--mode", "verify-stage"], capture_output=True, text=True, timeout=15)
    assert verified.returncode == 0, verified.stderr


def test_activation_preserves_old_release_and_runs(tmp_path):
    root, old_sha, new_sha, args = _two_releases(tmp_path)
    run = root / "evolve/runs/old-run"
    run.mkdir()
    result = run / "quality_jobs.jsonl"
    result.write_text('old measurements\n')
    staged = subprocess.run([*args, "--mode", "stage"], capture_output=True, text=True, timeout=15)
    assert staged.returncode == 0, staged.stderr
    active = subprocess.run([*args, "--mode", "activate"], capture_output=True, text=True, timeout=15)
    assert active.returncode == 0, active.stderr
    assert json.loads(active.stdout)["result"] == "activated"
    assert (root / "fedotllm").resolve() == root / "releases" / new_sha / "library/fedotllm"
    assert (root / "releases" / old_sha / "library").is_dir()
    assert result.read_text() == 'old measurements\n'
    assert json.loads((root / "releases" / new_sha / "installation.json").read_text())["result"] == "staged"
    assert json.loads((root / "releases" / new_sha / "activation.json").read_text())["result"] == "activated"


def test_staging_refuses_a_parallel_release_update(tmp_path):
    import fcntl

    root, old_sha, new_sha, args = _two_releases(tmp_path)
    with (root / ".library-update.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run([*args, "--mode", "stage"], capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    assert "another library update" in result.stderr
    assert (root / "current").resolve() == root / "releases" / old_sha / "library"
    assert not (root / "releases" / new_sha).exists()


@pytest.mark.parametrize("alias", ["fedotllm", "evolve/controller"])
def test_staging_refuses_aliases_pinned_directly_to_the_old_release(tmp_path, alias):
    root, old_sha, new_sha, args = _two_releases(tmp_path)
    path = root / alias
    path.unlink()
    old_target = root / "releases" / old_sha / "library"
    path.symlink_to(old_target / "fedotllm" if alias == "fedotllm" else old_target)
    result = subprocess.run([*args, "--mode", "stage"], capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    assert "alias layout" in result.stderr
    assert not (root / "releases" / new_sha).exists()


@pytest.mark.parametrize("tamper", ["old_file", "current", "new_file"])
def test_stage_or_activation_refuses_unexpected_installation(tmp_path, tamper):
    root, old_sha, new_sha, args = _two_releases(tmp_path)
    if tamper == "new_file":
        staged = subprocess.run([*args, "--mode", "stage"], capture_output=True, text=True, timeout=15)
        assert staged.returncode == 0, staged.stderr
        (root / "releases" / new_sha / "library/README.md").write_text("modified\n")
    elif tamper == "old_file":
        (root / "releases" / old_sha / "library/README.md").write_text("modified\n")
    else:
        (root / "current").unlink()
        (root / "current").symlink_to("releases/unexpected/library")
    before = (root / "current").readlink()
    result = subprocess.run([*args, "--mode", "activate" if tamper == "new_file" else "stage"],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    assert (root / "current").readlink() == before
    if tamper != "new_file":
        assert not (root / "releases" / new_sha).exists()


def test_install_publishes_one_library_and_preserves_the_old_controller_release(tmp_path):
    archive, version = make_release(tmp_path)
    root = tmp_path / "FEDOT.LLM"
    old_version = "a" * 64
    old_release = root / "evolve/releases" / old_version
    old_code = old_release / "controller"
    old_code.mkdir(parents=True)
    (old_code / "old_source.py").write_text("old version\n")
    (old_release / "installation.json").write_text(json.dumps({"result": "installed", "controller_sha256": old_version}))
    (root / "evolve/controller").symlink_to(f"releases/{old_version}/controller")
    run = root / "evolve/runs/old-run"
    run.mkdir(parents=True)
    (run / "quality_jobs.jsonl").write_text("old results\n")
    args = [*install_args(tmp_path, archive, version), "--expected-legacy-controller-sha256", old_version,
            "--mode", "install"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert (root / "fedotllm/agents/evolve/controller/__init__.py").read_bytes() == b"# controller\n"
    assert (root / "pyproject.toml").is_file() and (root / "README.md").is_file()
    assert (root / "fedotllm/web/style.css").read_bytes() == b"body {color: red}\n"
    assert (root / "evolve/controller").resolve() == (root / "current").resolve()
    assert (root / "fedotllm").resolve().parent == (root / "current").resolve()
    assert (run / "quality_jobs.jsonl").read_text() == "old results\n"
    assert (old_code / "old_source.py").read_text() == "old version\n"
    audit = json.loads((root / "releases" / version / "installation.json").read_text())
    assert audit["result"] == "installed" and audit["benchmark_started"] is False
    assert audit["previous_controller_target"] == f"releases/{old_version}/controller"


def test_unsafe_archive_is_rejected_before_creating_directories(tmp_path):
    archive, version = make_release(tmp_path, unsafe=True)
    result = subprocess.run([*install_args(tmp_path, archive, version), "--mode", "install"],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and "unsafe archive" in result.stderr
    assert not (tmp_path / "FEDOT.LLM").exists()
    assert not (tmp_path / "escaped").exists()


def test_changed_library_asset_is_rejected_even_when_archive_hash_matches(tmp_path):
    archive, version = make_release(tmp_path, corrupt=True)
    result = subprocess.run([*install_args(tmp_path, archive, version), "--mode", "install"],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and "file hash mismatch" in result.stderr
    assert not (tmp_path / "FEDOT.LLM").exists()


def test_installer_does_not_replace_existing_source_files(tmp_path):
    archive, version = make_release(tmp_path)
    root = tmp_path / "FEDOT.LLM"
    root.mkdir()
    (root / "README.md").write_text("existing manual text\n")
    result = subprocess.run([*install_args(tmp_path, archive, version), "--mode", "install"],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and "already exists" in result.stderr
    assert (root / "README.md").read_text() == "existing manual text\n"
    assert not (root / "releases").exists()


def test_unknown_legacy_controller_link_is_preserved(tmp_path):
    archive, version = make_release(tmp_path)
    evolve = tmp_path / "FEDOT.LLM/evolve"
    evolve.mkdir(parents=True)
    legacy = evolve / "controller"
    legacy.symlink_to("unknown-location")
    result = subprocess.run([*install_args(tmp_path, archive, version), "--mode", "install"],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and "legacy controller" in result.stderr
    assert legacy.readlink() == Path("unknown-location")


def test_verify_reads_installed_files_and_detects_changed_assets(tmp_path):
    archive, version = make_release(tmp_path)
    args = install_args(tmp_path, archive, version)
    installed = subprocess.run([*args, "--mode", "install"], capture_output=True, text=True, timeout=15)
    assert installed.returncode == 0, installed.stderr
    verified = subprocess.run([*args, "--mode", "verify"], capture_output=True, text=True, timeout=15)
    assert verified.returncode == 0, verified.stderr
    asset = tmp_path / "FEDOT.LLM/fedotllm/web/style.css"
    asset.write_text("changed after installation\n")
    verified = subprocess.run([*args, "--mode", "verify"], capture_output=True, text=True, timeout=15)
    assert verified.returncode != 0 and "installed file mismatch" in verified.stderr
    assert asset.read_text() == "changed after installation\n"


@pytest.mark.parametrize("name", ["fedotllm/agents/evolve/controller/unexpected.py", "fedotllm/web/unexpected.css"])
def test_verify_rejects_unmanifested_files_that_change_the_library(tmp_path, name):
    archive, version = make_release(tmp_path)
    args = install_args(tmp_path, archive, version)
    installed = subprocess.run([*args, "--mode", "install"], capture_output=True, text=True, timeout=15)
    assert installed.returncode == 0, installed.stderr
    path = tmp_path / "FEDOT.LLM" / name
    path.write_text("unexpected source or resource\n")
    verified = subprocess.run([*args, "--mode", "verify"], capture_output=True, text=True, timeout=15)
    assert verified.returncode != 0 and "installed tree mismatch" in verified.stderr
    assert path.read_text() == "unexpected source or resource\n"


@pytest.mark.parametrize("relative", ["", "library"])
def test_verify_rejects_a_release_directory_redirected_outside_the_installation(tmp_path, relative):
    archive, version = make_release(tmp_path)
    args = install_args(tmp_path, archive, version)
    installed = subprocess.run([*args, "--mode", "install"], capture_output=True, text=True, timeout=15)
    assert installed.returncode == 0, installed.stderr
    original = tmp_path / "FEDOT.LLM/releases" / version / relative
    moved = tmp_path / "outside-installation"
    original.rename(moved)
    original.symlink_to(moved, target_is_directory=True)
    verified = subprocess.run([*args, "--mode", "verify"], capture_output=True, text=True, timeout=15)
    assert verified.returncode != 0 and "unexpected installation path" in verified.stderr
    assert original.is_symlink() and moved.is_dir()
