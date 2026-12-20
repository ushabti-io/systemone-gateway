"""Download chosen files of one Hub repo into the HF cache; run by downloads.py as its own process (issue #20).

usage: python -m systemone_gateway.fetch REPO REVISION FILE [FILE ...]

A separate process, so a download never blocks the gateway and can be stopped at any point: the gateway sends
SIGINT, huggingface_hub removes its partial file, and the process exits. Files finish one by one; a file already in
the cache is skipped, so starting the job again goes on where it stopped (at file granularity: huggingface_hub
1.x does not resume a partial file).

REVISION is the commit the gateway planned with; once every file is in, refs/main is pointed at it.
The token is `HF_TOKEN` from the environment this process inherits; it is never passed on the command line.
Writes one JSON object per line to stdout: {"file", "done": true} after each file, {"error", "status"} on failure.
"""
import json
import os
import re
import sys
from pathlib import Path


def emit(**kw) -> None:
    print(json.dumps(kw), flush=True)


def point_main(repo: str, commit: str, root: Path | None = None) -> None:
    """Point refs/main at the commit just fetched, as a download by branch would: the job fetched every file at
    one commit (so none mixes snapshots), and `hf://org/name` references in the config resolve through refs/main."""
    if root is None:
        from huggingface_hub import constants
        root = Path(constants.HF_HUB_CACHE)
    refs = root / ("models--" + repo.replace("/", "--")) / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    tmp = refs / ".main.systemone-gateway"
    tmp.write_text(commit)
    os.replace(tmp, refs / "main")


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        emit(error="usage: fetch REPO REVISION FILE [FILE ...]", status=2)
        return 2
    repo, revision, files = argv[0], argv[1], argv[2:]
    from huggingface_hub import hf_hub_download
    token = os.environ.get("HF_TOKEN") or False
    try:
        for f in files:
            hf_hub_download(repo, f, revision=revision, token=token, library_name="systemone-gateway")
            emit(file=f, done=True)
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            point_main(repo, revision)
    except KeyboardInterrupt:
        emit(error="stopped", status=130)
        return 130
    except Exception as e:                       # noqa: BLE001 (reported to the gateway, which decides)
        from .hub import HubError, _errors
        try:
            err = _errors(e, repo)
        except Exception:                        # noqa: BLE001 (not a Hub error: report its type only)
            err = HubError(500, f"download failed: {type(e).__name__}")
        emit(error=err.detail, status=err.status)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
