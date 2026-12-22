"""Validate optional seek-optimized copies against their original video."""
import json
from pathlib import Path


def source_signature(path):
    stat = Path(path).stat()
    return {"size":stat.st_size, "mtime_ns":stat.st_mtime_ns,
            "ctime_ns":stat.st_ctime_ns, "inode":stat.st_ino}


def seekable_video(path):
    path = Path(path)
    candidate = path.with_name(path.stem + ".seek2.mp4")
    manifest = candidate.with_suffix(".json")
    try:
        if candidate.resolve().parent != path.parent or manifest.resolve().parent != path.parent:
            return path
        record = json.loads(manifest.read_text())
        if (record["source_signature"] == source_signature(path)
                and record["output_size"] == candidate.stat().st_size):
            return candidate
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        pass
    return path
