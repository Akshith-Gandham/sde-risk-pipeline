import hashlib
import json
import platform
import subprocess
import sys
import time


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_result(path, metrics, seeds=(), data_files=(), config=None, started=None):
    m = {
        "git_sha": _git("rev-parse", "--short", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "config": config or {},
        "data_sha256": {f: file_sha256(f) for f in data_files},
        "seeds": list(seeds),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "wall_seconds": round(time.time() - started, 1) if started else None,
    }
    with open(path, "w") as f:
        json.dump({"manifest": m, "metrics": metrics}, f, indent=1)
