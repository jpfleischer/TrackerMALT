"""Download and verify the exact model checkpoints used for feature recovery."""

import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

SEGMENTATION_SHA256 = "cabe90049795dfc9a370b7934d6dec7f6b9e44a20e573b0ff81b7e205512c872"
COTRACKER_SHA256 = "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834"


def checkpoint(path, url, sha256):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        # Multiple workers can start concurrently. Each verifies its own
        # temporary download before making it visible to other workers.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            urllib.request.urlretrieve(url, temporary)
            if digest(temporary) != sha256:
                raise RuntimeError(f"Unexpected checkpoint contents: {path.name}")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    if digest(path) != sha256:
        raise RuntimeError(f"Unexpected checkpoint contents: {path.name}")
    return str(path)


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def checkpoints(directory):
    directory = Path(directory)
    return (
        checkpoint(
            directory / "yolo11l-seg.pt",
            "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l-seg.pt",
            SEGMENTATION_SHA256,
        ),
        checkpoint(
            directory / "scaled_offline.pth",
            "https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth",
            COTRACKER_SHA256,
        ),
    )
