"""Stands in for `python -m systemone_gateway.fetch` in tests: no network, writes into HF_HUB_CACHE.

usage: python fake_fetch.py REPO REVISION FILE [FILE ...]
For each file it grows a `blobs/<n>.<id>.incomplete` file in 4 steps of 0.1 s (FAKE_FETCH_STEP_S), then puts the
file in `snapshots/<commit>/` (and `refs/REVISION` for a branch) and prints {"file", "done": true}, the same lines as the real fetch. A file named
with "fail" prints {"error", "status": 403} and exits 1. A file named with "hang" never finishes. SIGINT removes the
partial file and exits 130, as huggingface_hub does.
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path


def main(argv):
    repo, revision, files = argv[0], argv[1], argv[2:]
    root = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + repo.replace("/", "--"))
    commit = revision if len(revision) == 40 else "a" * 40
    blobs, snap = root / "blobs", root / "snapshots" / commit
    blobs.mkdir(parents=True, exist_ok=True)
    if commit != revision:                    # a branch: record where it points, as huggingface_hub does
        (root / "refs").mkdir(exist_ok=True)
        (root / "refs" / revision).write_text(commit)
    step = float(os.environ.get("FAKE_FETCH_STEP_S", "0.1"))
    for f in files:
        if "fail" in f:
            print(json.dumps({"error": f"{repo} is gated and HF_TOKEN has no access", "status": 403}), flush=True)
            return 1
        part = blobs / f"{uuid.uuid4().hex}.{uuid.uuid4().hex[:8]}.incomplete"
        try:
            with part.open("wb") as out:
                for i in range(4 if "hang" not in f else 10 ** 6):
                    out.write(b"x" * 25)
                    out.flush()
                    time.sleep(step)
            dest = snap / f
            dest.parent.mkdir(parents=True, exist_ok=True)
            part.rename(dest)
        except KeyboardInterrupt:
            part.unlink(missing_ok=True)
            print(json.dumps({"error": "stopped", "status": 130}), flush=True)
            return 130
        print(json.dumps({"file": f, "done": True}), flush=True)
    if commit == revision:                    # a commit: point refs/main at it, as fetch.point_main does
        (root / "refs").mkdir(exist_ok=True)
        (root / "refs" / "main").write_text(commit)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
