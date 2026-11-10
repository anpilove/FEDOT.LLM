"""Install one FEDOT.LLM source release. Default check and verify are read-only.

Reviewed standalone stdlib entry point. No dependency installation, benchmarks,
process inspection, deletion, FEDOT source changes, or arbitrary commands.
"""

import argparse
import fcntl
import hashlib
import io
from contextlib import contextmanager, redirect_stdout
import json
import os
import shutil
import sys
import tarfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
DIRECTORIES = {"fedotllm", "tests", "docs", "docker", "examples"}
ROOT_FILES = {"README.md", "pyproject.toml", "LICENSE", "pytest.ini", "Makefile", ".gitignore"}


def write_audit(path, payload):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def verify_tree(code, files, parser):
    actual = set()
    for path in code.rglob("*"):
        relative = path.relative_to(code)
        if path.is_symlink():
            parser.error(f"installed tree mismatch: unexpected symlink {relative}")
        if path.is_file():
            if "__pycache__" in relative.parts and path.suffix == ".pyc":
                continue
            actual.add(relative.as_posix())
    if actual != set(files):
        parser.error(f"installed tree mismatch: extra={sorted(actual - set(files))}, missing={sorted(set(files) - actual)}")
    for name, data in files.items():
        path = code / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            parser.error(f"installed file mismatch: {path}")


def verify_previous(root, sha, entries, parser):
    previous = root / "releases" / sha
    old_code = previous / "library"
    current = root / "current"
    if not current.is_symlink() or current.resolve() != old_code.resolve():
        parser.error("current release is not the explicitly pinned previous library")
    old_audit = json.loads((previous / "installation.json").read_text())
    if old_audit.get("library_sha256") != sha:
        parser.error("previous installation audit mismatch")
    if old_audit.get("result") != "installed":
        activation = previous / "activation.json"
        if not activation.is_file() or json.loads(activation.read_text()).get("result") != "activated":
            parser.error("previous release has no successful activation audit")
    archive = previous / "fedotllm.tar.gz"
    with redirect_stdout(io.StringIO()):
        main(["--mode", "verify", "--root", str(root), "--archive", str(archive),
              "--archive-sha256", hashlib.sha256(archive.read_bytes()).hexdigest(),
              "--library-sha256", sha])
    manifest = json.loads((old_code / "release.json").read_text())
    old_entries = sorted({Path(name).parts[0] for name in manifest["files"]})
    if old_entries != entries:
        parser.error("release root entries changed; staging requires an unchanged alias layout")
    for name in entries:
        alias = root / name
        if not alias.is_symlink() or alias.readlink() != Path("current") / name:
            parser.error(f"unexpected alias layout: {alias}")
    legacy = root / "evolve/controller"
    if not legacy.is_symlink() or legacy.readlink() != Path("../current"):
        parser.error(f"unexpected alias layout: {legacy}")
    return str(current.readlink())


@contextmanager
def update_lock(root, parser):
    path = root / ".library-update.lock"
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another library update is already running")
        yield
    finally:
        os.close(descriptor)


def main(argv=None, *, _lock_held=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "install", "verify", "stage", "verify-stage", "activate"), default="check")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--library-sha256", required=True)
    parser.add_argument("--expected-legacy-controller-sha256")
    parser.add_argument("--expected-current-library-sha256")
    parser.add_argument("--archive-inputs", action="store_true")
    args = parser.parse_args(argv)
    for name in ("library_sha256", "expected_legacy_controller_sha256", "expected_current_library_sha256"):
        value = getattr(args, name)
        if value is not None and (len(value) != 64 or any(c not in "0123456789abcdef" for c in value)):
            parser.error(f"invalid {name}")
    root = args.root
    if not root.is_absolute() or root == Path("/") or ".." in root.parts:
        parser.error("root must be an explicit absolute project directory")
    evolve = root / "evolve"
    runs = evolve / "runs"
    releases = root / "releases"
    current = root / "current"
    release = releases / args.library_sha256
    code = release / "library"
    legacy = evolve / "controller"
    for path in (root, evolve, runs, releases, release, code):
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            parser.error(f"unexpected installation path: {path}")
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != args.archive_sha256:
        parser.error("archive hash mismatch")
    files = {}
    with tarfile.open(args.archive) as archive:
        for member in archive.getmembers():
            path = Path(member.name)
            if (not member.isfile() or path.is_absolute() or ".." in path.parts
                    or member.name != path.as_posix() or member.name in files):
                parser.error(f"unsafe archive member: {member.name}")
            research_source = (member.name == "research/evolve/README.md" or
                               (path.parent.as_posix() == "research/evolve/scripts" and path.suffix == ".py"))
            if not (member.name in ROOT_FILES | {"release.json"} or path.parts[0] in DIRECTORIES or research_source):
                parser.error(f"unexpected library file: {member.name}")
            files[member.name] = archive.extractfile(member).read()
    if "release.json" not in files:
        parser.error("missing release manifest")
    manifest = json.loads(files["release.json"])
    expected = manifest.get("files") or {}
    if set(expected) != set(files) - {"release.json"}:
        parser.error("release file manifest mismatch")
    if not {"README.md", "pyproject.toml", "LICENSE"} <= set(expected):
        parser.error("missing library metadata")
    library = hashlib.sha256()
    controller = hashlib.sha256()
    for name in sorted(expected):
        data = files[name]
        if hashlib.sha256(data).hexdigest() != expected[name]:
            parser.error(f"file hash mismatch: {name}")
        library.update(name.encode() + b"\0" + data)
        if name.startswith("fedotllm/") and Path(name).suffix in {".py", ".json", ".yaml", ".yml"}:
            controller.update(name.removeprefix("fedotllm/").encode() + data)
    if library.hexdigest() != args.library_sha256 or manifest.get("library_sha256") != args.library_sha256:
        parser.error("library hash mismatch")
    if controller.hexdigest() != manifest.get("controller_sha256"):
        parser.error("controller hash mismatch")
    entries = sorted({Path(name).parts[0] for name in expected})
    previous_target = None
    updating = args.expected_current_library_sha256 is not None
    if args.mode in {"stage", "verify-stage", "activate"} and not updating:
        parser.error("staging/activation requires expected-current-library-sha256")
    if updating:
        if args.mode not in {"check", "stage", "verify-stage", "activate"} or args.expected_legacy_controller_sha256:
            parser.error("current-release pin is only valid for staging/activation")
        previous_target = verify_previous(root, args.expected_current_library_sha256, entries, parser)
        if args.mode in {"stage", "activate"} and not _lock_held:
            with update_lock(root, parser):
                return main(argv, _lock_held=True)
        if args.mode in {"check", "stage"}:
            if os.path.lexists(release):
                parser.error(f"already exists; preserving installation path: {release}")
        else:
            verify_tree(code, files, parser)
            staged_audit = json.loads((release / "installation.json").read_text())
            if staged_audit.get("result") != "staged" or staged_audit.get("library_sha256") != args.library_sha256:
                parser.error("staged release audit mismatch")
            if args.mode == "activate" and os.path.lexists(release / "activation.json"):
                parser.error("activation audit already exists; preserve previous activation")
    elif args.mode != "verify":
        for path in [current, release, *(root / name for name in entries)]:
            if os.path.lexists(path):
                parser.error(f"already exists; preserving installation path: {path}")
        if os.path.lexists(legacy):
            old_sha = args.expected_legacy_controller_sha256
            old_release = evolve / "releases" / (old_sha or "missing")
            old_code = old_release / "controller"
            if (old_sha is None or not legacy.is_symlink() or not old_code.is_dir()
                    or legacy.resolve() != old_code.resolve()):
                parser.error("legacy controller is not the explicitly pinned prior installation")
            old_audit = json.loads((old_release / "installation.json").read_text())
            if old_audit.get("result") != "installed" or old_audit.get("controller_sha256") != old_sha:
                parser.error("legacy controller installation audit mismatch")
            previous_target = str(legacy.readlink())
    else:
        if not current.is_symlink() or current.resolve() != code.resolve():
            parser.error("installed current release mismatch")
        for name in entries:
            alias = root / name
            if not alias.is_symlink() or alias.resolve() != (code / name).resolve():
                parser.error(f"installed library alias mismatch: {alias}")
        if not legacy.is_symlink() or legacy.resolve() != code.resolve():
            parser.error("installed controller alias mismatch")
        verify_tree(code, files, parser)
    if args.archive_inputs:
        if args.mode not in {"check", "install", "stage"}:
            parser.error("archive-inputs is only valid for check/install/stage")
        for source in (args.archive, Path(__file__)):
            if (source.is_symlink() or source.parent.resolve() != Path.home().resolve()
                    or not source.name.startswith("_fedotllm-")):
                parser.error("archive-inputs accepts only named delivery files in the user's home")
    audit = {"name": "FEDOT.LLM", "time": datetime.now(timezone.utc).isoformat(), "mode": args.mode,
             "arguments": vars(args) | {"root": str(root), "archive": str(args.archive)},
             "installer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "library_sha256": args.library_sha256, "controller_sha256": controller.hexdigest(),
             "archive_sha256": args.archive_sha256, "previous_controller_target": previous_target,
             "affected_paths": [str(release), str(current), *(str(root / name) for name in entries), str(legacy), str(runs)],
             "result": "verified" if args.mode == "verify" else "checked", "benchmark_started": False}
    if updating:
        audit["affected_paths"] = [str(release)]
        if args.mode in {"stage", "activate"}:
            audit["affected_paths"].append(str(root / ".library-update.lock"))
        if args.mode == "activate":
            audit["affected_paths"].append(str(current))
        if args.mode == "verify-stage":
            audit["result"] = "verified-stage"
    if args.mode in {"install", "stage"}:
        release.mkdir(parents=True, exist_ok=False)
        audit_path = release / "installation.json"
        audit["result"] = "installing"
        write_audit(audit_path, audit)
        try:
            code.mkdir()
            for name, data in files.items():
                target = code / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
            if args.mode == "install":
                runs.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.archive, release / "fedotllm.tar.gz")
            if args.mode == "install":
                for name in entries:
                    (root / name).symlink_to(Path("current") / name, target_is_directory=name in DIRECTORIES | {"research"})
                current.symlink_to(code.relative_to(root), target_is_directory=True)
                if previous_target is None:
                    legacy.symlink_to("../current", target_is_directory=True)
                else:
                    # Atomic replacement of this installation's known compatibility link.
                    temporary = legacy.with_name(f".controller.{uuid.uuid4().hex}.tmp")
                    temporary.symlink_to("../current", target_is_directory=True)
                    temporary.replace(legacy)
            if args.archive_inputs:
                args.archive.replace(release / "fedotllm.tar.gz")
                Path(__file__).replace(release / "installer.py")
                audit["archived_inputs"] = [str(release / "fedotllm.tar.gz"), str(release / "installer.py")]
            audit["result"] = "installed" if args.mode == "install" else "staged"
            write_audit(audit_path, audit)
        except BaseException as exc:
            audit.update(result="installation_failed", error=f"{type(exc).__name__}: {exc}")
            try:
                write_audit(audit_path, audit)
            except OSError as persist_error:
                if hasattr(exc, "add_note"):
                    exc.add_note(f"installation audit failed: {persist_error}")
            raise
    if args.mode == "activate":
        audit_path = release / "activation.json"
        audit["result"] = "activating"
        write_audit(audit_path, audit)
        temporary = root / f".current.{uuid.uuid4().hex}.tmp"
        try:
            verify_previous(root, args.expected_current_library_sha256, entries, parser)
            if str(current.readlink()) != previous_target:
                parser.error("current changed during activation")
            temporary.symlink_to(code.relative_to(root), target_is_directory=True)
            temporary.replace(current)
            descriptor = os.open(root, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            audit["result"] = "activated"
            write_audit(audit_path, audit)
        except BaseException as exc:
            audit.update(result="activation_failed", error=f"{type(exc).__name__}: {exc}",
                         actual_current_target=str(current.readlink()) if current.is_symlink() else None)
            try:
                write_audit(audit_path, audit)
            except OSError as persist_error:
                if hasattr(exc, "add_note"):
                    exc.add_note(f"activation audit failed: {persist_error}")
            raise
    print(json.dumps(audit, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
