"""Bundle library sources, resources and documentation; exclude runtime data."""

import argparse
import hashlib
import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path


SOURCE_DIRECTORIES = ("fedotllm", "tests", "docs", "docker", "examples")
ROOT_FILES = ("README.md", "pyproject.toml", "LICENSE", "pytest.ini", "Makefile", ".gitignore")
EXTENSIONS = {".py", ".json", ".yaml", ".yml", ".md", ".txt", ".css", ".html", ".js", ".png", ".svg", ".pdf"}
EXCLUDED_PARTS = {"cache", "__pycache__", "_build", "output", ".pytest_cache", ".ipynb_checkpoints"}
EXACT_RESOURCES = ("fedotllm/web/.streamlit/config.toml",)


def collect_files(root):
    files = {}
    for name in ROOT_FILES:
        path = root / name
        if path.is_file() and not path.is_symlink():
            files[name] = path.read_bytes()
    for required in ("README.md", "pyproject.toml", "LICENSE"):
        if required not in files:
            raise ValueError(f"missing library metadata: {required}")
    for directory in SOURCE_DIRECTORIES:
        base = root / directory
        if base.is_symlink():
            raise ValueError(f"source directory is a symlink: {base}")
        for path in sorted(base.rglob("*")):
            relative = path.relative_to(root)
            if (path.is_file() and not path.is_symlink() and not EXCLUDED_PARTS.intersection(relative.parts)
                    and not any(part.startswith(".") for part in relative.parts)
                    and (path.suffix in EXTENSIONS or path.name in {"run.Dockerfile", "run.Dockerfile.dockerignore"})):
                files[relative.as_posix()] = path.read_bytes()
    # Reviewed application config is a resource; other hidden files stay excluded.
    for name in EXACT_RESOURCES:
        path = root / name
        if path.is_file() and not path.is_symlink():
            files[name] = path.read_bytes()
    # Existing tests use these source utilities; campaign artifacts are excluded.
    scripts = root / "research/evolve/scripts"
    if scripts.is_symlink():
        raise ValueError(f"source directory is a symlink: {scripts}")
    for path in sorted(scripts.glob("*.py")):
        if path.is_file() and not path.is_symlink():
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    research_readme = root / "research/evolve/README.md"
    if research_readme.is_file() and not research_readme.is_symlink():
        files[research_readme.relative_to(root).as_posix()] = research_readme.read_bytes()
    if not any(name.startswith("fedotllm/") for name in files):
        raise ValueError("missing fedotllm package")
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    files = collect_files(args.source.resolve())
    library = hashlib.sha256()
    controller = hashlib.sha256()
    for name, data in sorted(files.items()):
        library.update(name.encode() + b"\0" + data)
        if name.startswith("fedotllm/") and Path(name).suffix in {".py", ".json", ".yaml", ".yml"}:
            controller.update(name.removeprefix("fedotllm/").encode() + data)
    version = library.hexdigest()
    manifest = {"name": "FEDOT.LLM", "created_at": datetime.now(timezone.utc).isoformat(),
                "library_sha256": version, "controller_sha256": controller.hexdigest(),
                "controller_module": "fedotllm.agents.evolve.controller",
                "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
    destination = args.output.resolve() / version
    destination.mkdir(parents=True, exist_ok=False)
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    (destination / "release.json").write_bytes(manifest_bytes)
    archive_path = destination / "fedotllm.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for name, data in sorted((files | {"release.json": manifest_bytes}).items()):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mode = 0o644
            archive.addfile(member, io.BytesIO(data))
    installer = Path(__file__).with_name("install.py")
    result = {"library_sha256": version, "controller_sha256": controller.hexdigest(),
              "file_count": len(files), "archive": str(archive_path),
              "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
              "installer": str(installer), "installer_sha256": hashlib.sha256(installer.read_bytes()).hexdigest()}
    (destination / "build.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
