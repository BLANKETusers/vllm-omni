"""Record loaded checkpoint files and compare them to local Hub download metadata."""

import hashlib
import json
import sys
from pathlib import Path


def checkpoint(directory: Path) -> dict:
    files = {}
    metadata = directory / ".cache/huggingface/download"
    for path in sorted(directory.rglob("*")):
        name = path.relative_to(directory)
        if name.parts[0] == "assets" or any(part.startswith(".") for part in name.parts):
            continue
        if not path.is_file() or path.name in {"README.md", "LICENSE"}:
            continue
        size = path.stat().st_size
        local = metadata / f"{name}.metadata"
        revision, etag = local.read_text().splitlines()[:2] if local.exists() else (None, None)
        with path.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if etag is None:
            matches = None
        elif len(etag) == 64:
            matches = sha256 == etag
        else:
            git_blob = f"blob {size}\0".encode() + path.read_bytes()
            matches = hashlib.sha1(git_blob).hexdigest() == etag
        files[str(name)] = {
            "bytes": size,
            "sha256": sha256,
            "download_revision": revision,
            "matches_download_metadata": matches,
        }
    return files


if __name__ == "__main__":
    result = {Path(p).name: checkpoint(Path(p)) for p in sys.argv[1:]}
    print(json.dumps(result, indent=2))
