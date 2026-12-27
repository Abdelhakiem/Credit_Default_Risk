import hashlib
import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git_command(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args],
        cwd=PROJECT_ROOT,
        text=True,
    ).strip()


def collect_lineage(
    train_path: Path,
    test_path: Path,
) -> dict:
    pointers = sorted((PROJECT_ROOT / "data" / "raw").glob("*.dvc"))

    if len(pointers) != 5:
        raise ValueError("Expected five raw dataset pointers")

    raw_versions = {path.name: sha256_file(path) for path in pointers}

    data_version = hashlib.sha256(
        json.dumps(
            raw_versions,
            sort_keys=True,
        ).encode()
    ).hexdigest()

    return {
        "git_commit": git_command("rev-parse", "HEAD"),
        "git_dirty": bool(git_command("status", "--porcelain")),
        "data_version": data_version,
        "raw_dvc_pointer_hashes": raw_versions,
        "processed_train_sha256": sha256_file(train_path),
        "processed_test_sha256": sha256_file(test_path),
    }
