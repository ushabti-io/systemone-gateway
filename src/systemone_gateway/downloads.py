"""Model downloads for the dashboard (issue #20, SPEC 3.8): one job list, two ways to fetch.

- `router`: a GGUF for a configured llama-server router upstream (`kind: llama-router`). The router downloads it
  itself; the gateway only calls its API: `POST /models` starts, `GET /models` reports progress, `POST
  /models/unload` pauses (partial files kept), `DELETE /models` cancels (llama.cpp tools/server README, router
  section). Nothing of the router is re-implemented here.
- `hf`: anything else (MLX, safetensors, a GGUF with no router). The chosen files go into the standard HF cache
  through `huggingface_hub.hf_hub_download`, run by `python -m systemone_gateway.fetch` in its own process group, so
  the event loop never blocks and cancel can stop it at once (SIGINT, then SIGKILL).

What may be downloaded is checked against the Hub's own file list for the repo; the command line of the fetch
process is built here from fixed parts plus those checked names, never from raw request text, and no shell is used.
Jobs live in memory: they survive a page reload, not a gateway restart. One job runs at a time; others queue.
Before a job starts, free space on the target volume must cover the bytes still to fetch plus a margin.
"""
import asyncio
import itertools
import json
import os
import re
import shutil
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .logs import log

MARGIN_BYTES = 2 * 1024 ** 3           # free space kept after a download: 2 GiB ...
MARGIN_SHARE = 0.05                    # ... plus 5 % of the download
POLL_GRACE_S = 30                      # router polls may fail this long before the job counts as failed
UNLISTED_S = 60                        # a router download not listed by then has failed
POLL_S = 1.0                           # how often progress is read (router API, cache folder)
FETCH = [sys.executable, "-m", "systemone_gateway.fetch"]      # tests point this at a stand-in
ACTIVE = ("queued", "running")
QUANT = re.compile(r"(?i)[-_.]((?:IQ|Q)\d[\w]*|BF16|F16|F32)$")


class DownloadError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


@dataclass
class Job:
    id: str
    via: str                           # "hf" or "router"
    repo: str
    files: list[str]
    size: int                          # bytes of all chosen files
    todo: int                          # bytes not yet in the cache when the job was made
    revision: str = "main"
    sha: str | None = None             # the commit main pointed to at planning; cache checks use it
    upstream: str | None = None
    model: str | None = None           # router: "org/name:TAG"
    state: str = "queued"              # queued, running, paused, done, failed, cancelled
    done: int = 0                      # bytes fetched so far (of `todo`)
    detail: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    files_done: list[str] = field(default_factory=list)
    sizes: dict[str, int] = field(default_factory=dict, repr=False)
    _proc: asyncio.subprocess.Process | None = field(default=None, repr=False)
    _task: asyncio.Task | None = field(default=None, repr=False)
    _stop: str | None = field(default=None, repr=False)
    _up: object | None = field(default=None, repr=False)      # the router upstream the job was started on       # "cancel" or "pause" while being stopped

    def public(self) -> dict:
        return {"id": self.id, "via": self.via, "repo": self.repo, "files": self.files, "revision": self.revision,
                "upstream": self.upstream, "model": self.model, "state": self.state, "size": self.size,
                "todo": self.todo, "done": self.done, "detail": self.detail, "created": self.created,
                "finished": self.finished, "files_done": self.files_done,
                "progress": round(min(1.0, self.done / self.todo), 4) if self.todo else (
                    1.0 if self.state == "done" else 0.0)}


def router_tag(path: str) -> str | None:
    """The quant tag llama-server takes after the colon (`org/repo:Q4_K_M`), from a GGUF file name."""
    stem = re.sub(r"(?i)(-\d{5}-of-\d{5})?\.gguf$", "", path.rsplit("/", 1)[-1])
    m = QUANT.search(stem)
    return m.group(1).upper() if m else None


def routers_of(app) -> list[str]:
    """Keys of the llama-server router upstreams in use (an upstream no model refers to is not built)."""
    return [k for k, u in app.state.upstreams.items() if u.cfg.kind == "llama-router"]


def free_bytes(path: Path) -> int:
    """Free space on the volume that holds `path` (its nearest existing parent)."""
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def needed(todo: int) -> int:
    return todo + MARGIN_BYTES + int(todo * MARGIN_SHARE)


def _cached(repo: str, revision: str, f: str) -> bool:
    from huggingface_hub import try_to_load_from_cache
    from .inventory import hf_root
    hit = try_to_load_from_cache(repo, f, revision=revision, cache_dir=str(hf_root()))
    return isinstance(hit, str)


class Downloads:
    def __init__(self, app):
        self.app = app
        self.jobs: dict[str, Job] = {}
        self._ids = itertools.count(1)
        self._slot = asyncio.Semaphore(1)            # one job at a time; the rest wait in order

    def rows(self) -> list[dict]:
        return [j.public() for j in sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)]

    def get(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise DownloadError(404, f"no download {job_id!r}")
        return self.jobs[job_id]

    # ---- planning -------------------------------------------------------------------------------------------

    async def plan(self, data: dict) -> dict:
        """Check a request and say what it would fetch, without starting it. Raises DownloadError."""
        from . import hub
        repo, files, via = data.get("repo"), data.get("files"), data.get("via") or "hf"
        if isinstance(files, str):
            files = [f for f in files.splitlines() if f]          # a form sends one name per line
        if not isinstance(repo, str) or not isinstance(files, list) or not files or \
                not all(isinstance(f, str) for f in files):
            raise DownloadError(422, "send repo and a non-empty list of files")
        if via not in ("hf", "router"):
            raise DownloadError(422, "via must be hf or router")
        try:
            m = await asyncio.to_thread(hub.model, repo, False)
        except hub.HubError as e:
            raise DownloadError(e.status, e.detail) from e
        sizes = {f["path"]: f["size"] or 0 for f in m["files"]}
        unknown = [f for f in files if f not in sizes]
        if unknown:
            raise DownloadError(422, f"not files of {repo}: {', '.join(unknown[:5])}")
        files = list(dict.fromkeys(files))
        # One commit for the whole job: the cache checks and every file fetched use the commit `main` pointed to
        # when the job was planned. fetch.py then points refs/main at it, which `hf://org/name` references in the
        # config resolve through (config.local_path).
        revision = m.get("sha") or "main"
        router = None
        if via == "router":
            router = self._router_target(data.get("upstream"), m["id"], files)
            # The router is sent only `org/repo:TAG` and fetches every part of that quant, so the plan (and the disk
            # check) counts all of them, not just the parts named in the request.
            tag = router["model"].rsplit(":", 1)[1]
            files = [f for f in sizes if f.lower().endswith(".gguf") and router_tag(f) == tag
                     and not f.rsplit("/", 1)[-1].lower().startswith("mmproj")]
        size = sum(sizes[f] for f in files)
        plan = {"repo": m["id"], "files": files, "via": via, "revision": revision, "sha": m.get("sha"), "size": size,
                "upstream": None, "model": None, "sizes": {f: sizes[f] for f in files}}
        if router:
            plan.update(router)
        # llama-server's router also downloads into the Hugging Face cache unless its LLAMA_CACHE says otherwise
        # (seen with llama-server 1.2.0), so the same cache check and volume apply to both ways.
        target = self._target(plan)
        # Cache checks use the planned commit, not the local refs/main, which may name an older snapshot. A router
        # with its own LLAMA_CACHE keeps files elsewhere: nothing there is counted as cached.
        have = [] if target is None else await asyncio.to_thread(
            lambda: [f for f in files if _cached(m["id"], revision, f)])
        todo = size - sum(sizes[f] for f in have)
        target = target or self._router_cache(plan["upstream"])
        plan["cached"] = have
        free = await asyncio.to_thread(free_bytes, target)
        plan.update(todo=todo, free=free, needs=needed(todo), enough=free >= needed(todo))
        return plan

    def _router_cache(self, key: str | None) -> Path | None:
        """LLAMA_CACHE from a router upstream's launch env, when it sets one (the router then writes there)."""
        u = self.app.state.upstreams.get(key) if key else None
        launch = getattr(getattr(u, "cfg", None), "launch", None)
        env = getattr(launch, "env", None) or {}
        return Path(os.path.expanduser(env["LLAMA_CACHE"])) if env.get("LLAMA_CACHE") else None

    def _target(self, plan: dict) -> Path | None:
        """The HF cache, where both ways write, or None for a router with its own LLAMA_CACHE."""
        from .inventory import hf_root
        if plan.get("via") == "router" and self._router_cache(plan.get("upstream")) is not None:
            return None
        return hf_root()

    def _router_target(self, key, repo: str, files: list[str]) -> dict:
        routers = routers_of(self.app)
        if key is None and len(routers) == 1:
            key = routers[0]
        if key not in routers:
            raise DownloadError(422, "via router needs upstream: one of the upstreams with kind llama-router"
                                     + (f" ({', '.join(routers)})" if routers else " (none configured)"))
        tags = {router_tag(f) for f in files}
        if len(tags) != 1 or None in tags or not all(f.lower().endswith(".gguf") for f in files):
            raise DownloadError(422, "via router takes the files of one GGUF quant (one tag such as Q4_K_M)")
        return {"upstream": key, "model": f"{repo}:{tags.pop()}"}

    # ---- jobs -----------------------------------------------------------------------------------------------

    async def start(self, data: dict) -> Job:
        plan = await self.plan(data)
        if not plan["enough"]:
            raise DownloadError(507, f"not enough free disk space: {plan['todo']} bytes to fetch plus a margin "
                                     f"needs {plan['needs']}, {plan['free']} free")
        self._conflict(plan["repo"], plan["files"])
        job = Job(id=str(next(self._ids)), via=plan["via"], repo=plan["repo"], files=plan["files"],
                  size=plan["size"], todo=plan["todo"], revision=plan["revision"], sha=plan["sha"], upstream=plan["upstream"],
                  model=plan["model"], sizes=plan["sizes"])
        self.jobs[job.id] = job
        log.info("download %s: queued %s %s (%d files, %d bytes) via %s", job.id, job.repo,
                 job.model or "", len(job.files), job.todo, job.via)
        self._run(job)
        return job

    def _run(self, job: Job) -> None:
        job.state, job._stop, job.detail, job.finished = "queued", None, None, None
        if job._up is not None and getattr(job._up, "retired", False):
            job._up = None                           # resume after a reload: the paused files are on the old one
        job._task = asyncio.create_task(self._job(job))

    async def _job(self, job: Job) -> None:
        async with self._slot:
            if job._stop:                                    # cancelled while it waited
                return self._end(job, "cancelled" if job._stop == "cancel" else "paused")
            job.state = "running"
            try:
                await self._space_ok(job)                    # again: queued jobs and resumes passed it earlier
                if job.via == "router":
                    await self._router(job)
                else:
                    await self._hf(job)
            except DownloadError as e:
                self._end(job, "failed", e.detail)
            except asyncio.CancelledError:
                self._end(job, "cancelled", "gateway shutting down")
                raise
            except Exception as e:                           # noqa: BLE001 (one job's failure must not end others)
                self._end(job, "failed", f"{type(e).__name__}: {e}")

    async def _space_ok(self, job: Job) -> None:
        """Refuse to start when the files still missing no longer fit, as checked when the job was made."""
        target = self._target({"via": job.via, "upstream": job.upstream})
        missing = job.files if target is None else await asyncio.to_thread(
            lambda: [f for f in job.files if not _cached(job.repo, job.revision, f)])
        left = sum(job.sizes.get(f, 0) for f in missing)
        free = await asyncio.to_thread(free_bytes, target or self._router_cache(job.upstream))
        if free < needed(left):
            raise DownloadError(507, f"not enough free disk space: {left} bytes to fetch plus a margin needs "
                                     f"{needed(left)}, {free} free")

    def _end(self, job: Job, state: str, detail: str | None = None) -> None:
        job.state, job.detail, job.finished = state, detail, time.time()
        log.log(20 if state in ("done", "paused", "cancelled") else 30, "download %s: %s%s", job.id, state,
                f": {detail}" if detail else "")

    def _conflict(self, repo: str, files: list[str], skip: Job | None = None) -> None:
        """Refuse a second unfinished job for the same files: a router job's cancel would remove the other's."""
        for j in self.jobs.values():
            if j is not skip and j.state in ACTIVE + ("paused",) and j.repo == repo and set(j.files) & set(files):
                raise DownloadError(409, f"download {j.id} already has these files ({j.state})")

    async def action(self, job_id: str, action: str) -> Job:
        job = self.get(job_id)
        if action == "cancel":
            if job.state in ("done", "failed", "cancelled"):
                raise DownloadError(409, f"download {job.id} is already {job.state}")
            if job.state == "paused":
                if job.via == "router":
                    await self._router_call(job, "DELETE", "/models", params={"model": job.model})
                self._end(job, "cancelled")
                return job
            await self._stop(job, "cancel")
        elif action == "pause":
            if job.via != "router":
                raise DownloadError(409, "only router downloads can pause; cancel this one and start it again "
                                         "(files already fetched are kept)")
            if job.state not in ACTIVE:
                raise DownloadError(409, f"download {job.id} is {job.state}")
            await self._stop(job, "pause")
        elif action == "resume":
            if job.state not in ("paused", "failed", "cancelled"):
                raise DownloadError(409, f"download {job.id} is {job.state}")
            self._conflict(job.repo, job.files, skip=job)
            self._run(job)
        else:
            raise DownloadError(404, f"unknown action {action!r}; use cancel, pause or resume")
        return job

    async def _stop(self, job: Job, how: str) -> None:
        job._stop = how
        if job.state == "queued":
            return                                           # _job sees _stop when its turn comes
        if job.via == "router":
            try:
                await self._router_stop(job)
            except DownloadError:
                if job.state != "running":
                    raise
                # the router may not know the download yet (still starting): the watch loop sends it again
        elif job._proc is not None:
            await _interrupt(job._proc)
        if job._task is not None:
            await asyncio.wait([job._task], timeout=15)

    async def _router_stop(self, job: Job) -> None:
        if job._stop == "cancel":
            await self._router_call(job, "DELETE", "/models", params={"model": job.model})
        else:
            await self._router_call(job, "POST", "/models/unload", json={"model": job.model})

    async def close(self) -> None:
        """Gateway shutdown: stop running fetch processes (with their process group) and job tasks."""
        for job in self.jobs.values():
            if job._proc is not None and job._proc.returncode is None:
                job._stop = "cancel"
                await _interrupt(job._proc)
            if job._task is not None and not job._task.done():
                job._task.cancel()
        await asyncio.gather(*(j._task for j in self.jobs.values() if j._task), return_exceptions=True)

    # ---- hf: a fetch process --------------------------------------------------------------------------------

    async def _hf(self, job: Job) -> None:
        from .inventory import hf_root
        sizes = job.sizes
        todo = await asyncio.to_thread(lambda: [f for f in job.files if not _cached(job.repo, job.revision, f)])
        base = job.todo - sum(sizes.get(f, 0) for f in todo)  # bytes fetched by an earlier run of this job
        job.done = max(0, base)
        job.files_done = [f for f in job.files if f not in todo]
        if not todo:                                         # all in the cache: still point refs/main at it
            if re.fullmatch(r"[0-9a-f]{40}", job.revision or ""):
                from .fetch import point_main
                await asyncio.to_thread(point_main, job.repo, job.revision, hf_root())
            job.done = job.todo
            return self._end(job, "done")
        blobs = hf_root() / ("models--" + job.repo.replace("/", "--")) / "blobs"
        started = time.time()
        if job._stop:                                        # cancelled during the cache check: start nothing
            return self._end(job, "cancelled", "files already fetched are kept; resume fetches the rest")
        proc = job._proc = await asyncio.create_subprocess_exec(
            *FETCH, job.repo, job.revision, *todo, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, start_new_session=True)
        if job._stop:                                        # cancel came while the process was being made
            await _interrupt(proc)
        error, finished = None, 0
        lines: list[dict] = []
        reader = asyncio.create_task(_lines(proc.stdout, lines))
        try:
            while True:
                done, _ = await asyncio.wait([reader], timeout=POLL_S)
                for msg in _drain(lines):
                    if msg.get("done"):
                        job.files_done.append(msg["file"])
                        finished += sizes.get(msg["file"], 0)
                    elif msg.get("error"):
                        error = msg
                job.done = min(job.todo, max(0, base) + finished + _partial(blobs, started))
                if done:
                    break
            rc = await proc.wait()
        finally:
            job._proc = None
            if proc.returncode is None:
                await _interrupt(proc)
        if job._stop:
            return self._end(job, "cancelled", "files already fetched are kept; resume fetches the rest")
        if rc != 0:
            raise DownloadError((error or {}).get("status", 500),
                                (error or {}).get("error") or f"fetch exited with code {rc}")
        job.done = job.todo
        self._end(job, "done")

    # ---- router: llama-server's own download API ------------------------------------------------------------

    def _upstream(self, job: Job):
        """The upstream object the job started on. A config reload may put a new server under the same key; the
        job keeps talking to its own, so a cancel never reaches a different router."""
        if job._up is not None:
            return job._up
        u = self.app.state.upstreams.get(job.upstream)
        if u is None:
            raise DownloadError(409, f"upstream {job.upstream!r} is no longer configured")
        job._up = u
        return u

    async def _router_call(self, job: Job, method: str, path: str, **kw) -> dict:
        u = self._upstream(job)
        try:
            r = await u.client.request(method, f"{u.base_url}{path}", timeout=30, **kw)
        except httpx.HTTPError as e:
            raise DownloadError(503, f"router {job.upstream} not reachable: {type(e).__name__}") from e
        except RuntimeError as e:                    # its client was closed: a reload retired this upstream
            raise DownloadError(409, f"router {job.upstream} was changed by a config reload; start the download "
                                     "again") from e
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code >= 400:
            msg = (body.get("error") or {}).get("message") if isinstance(body.get("error"), dict) else None
            raise DownloadError(502 if r.status_code >= 500 else 422,
                                f"router {job.upstream} answered {r.status_code}: {msg or r.text[:200]}")
        return body

    async def _router(self, job: Job) -> None:
        from .backends import BackendUnavailable
        u = self._upstream(job)
        try:
            await u.ensure()                         # starts the router if it has a launch block
        except BackendUnavailable as e:
            raise DownloadError(503, f"router {job.upstream} unavailable: {e}") from e
        if job._stop:                                 # stopped while the router started: start nothing
            return self._end(job, "cancelled" if job._stop == "cancel" else "paused")
        events = asyncio.create_task(self._router_events(job, u))
        try:
            await self._router_call(job, "POST", "/models", json={"model": job.model})
            await self._router_watch(job)
        finally:
            events.cancel()
            await asyncio.gather(events, return_exceptions=True)

    async def _router_events(self, job: Job, u) -> None:
        """Byte progress from the router's `GET /models/sse` (`download_progress` events). llama-server 1.2.0 sends
        progress only there; its `GET /models` says `downloading` without numbers. Best effort: if the stream
        fails, the job still finishes by the state that `GET /models` reports."""
        try:
            async with u.client.stream("GET", f"{u.base_url}/models/sse", timeout=httpx.Timeout(30, read=None)) as r:
                if r.status_code != 200:
                    return
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    try:
                        ev = json.loads(line[5:])
                    except ValueError:
                        continue
                    if isinstance(ev, dict) and ev.get("event") == "download_progress" and \
                            str(ev.get("model", "")).lower() == job.model.lower():
                        _progress(job, ev.get("data"))
        except (httpx.HTTPError, RuntimeError):
            return

    async def _router_watch(self, job: Job) -> None:
        seen, polls, errors = False, 0, 0
        while True:
            polls += 1
            await asyncio.sleep(POLL_S)
            try:
                body = await self._router_call(job, "GET", "/models")
                errors = 0
            except DownloadError:
                errors += 1                           # the router may still be downloading: keep the slot
                if errors * POLL_S < POLL_GRACE_S and not job._stop:
                    continue
                # Give up, but leave nothing running unseen: ask the router to pause it (partial files kept), so
                # resume continues and the next job does not run beside it.
                try:
                    await self._router_call(job, "POST", "/models/unload", json={"model": job.model})
                except DownloadError:
                    pass
                raise
            entry = next((m for m in body.get("data", []) if str(m.get("id", "")).lower() == job.model.lower()),
                         None)
            st = (entry or {}).get("status") or {}
            value = st.get("value")
            if value == "downloading":
                seen = True
                if st.get("progress"):                # older routers put it here (llama.cpp README); 1.2.0 does not
                    _progress(job, st)
                if job._stop:                         # a stop sent before the download existed: send it again
                    try:
                        await self._router_stop(job)
                    except DownloadError:
                        pass
                continue
            if job._stop == "cancel":
                return self._end(job, "cancelled")
            if job._stop == "pause" or value == "incomplete":
                if job._stop == "pause":
                    return self._end(job, "paused", "partial files kept by the router; resume continues")
                raise DownloadError(502, "the router stopped the download (listed as incomplete); resume retries")
            if entry is None:
                if seen:
                    raise DownloadError(502, "the router dropped the download; see its log")
                if polls * POLL_S > UNLISTED_S:
                    raise DownloadError(502, f"the router never listed {job.model}; see its log")
                continue                              # not listed yet
            job.done = job.todo
            return self._end(job, "done")


def _progress(job: Job, data) -> None:
    """Sum `{"<file url>": {"done", "total"}}`, given directly or under `progress`, into the job."""
    if not isinstance(data, dict):
        return
    prog = data.get("progress") if isinstance(data.get("progress"), dict) else data
    files = [p for p in prog.values() if isinstance(p, dict)]
    if not files:
        return
    done = sum(int(p.get("done") or 0) for p in files)
    total = sum(int(p.get("total") or 0) for p in files)
    if total:
        job.todo = max(job.todo, total)
    job.done = min(job.todo, done)


async def _lines(stream, out: list) -> None:
    """Read JSON lines from the fetch process into `out` until EOF."""
    while True:
        raw = await stream.readline()
        if not raw:
            return
        try:
            msg = json.loads(raw)
        except ValueError:
            continue
        if isinstance(msg, dict):
            out.append(msg)


def _drain(lines: list) -> list:
    out = lines[:]
    del lines[:]
    return out


def _partial(blobs: Path, since: float) -> int:
    """Bytes in partial files huggingface_hub is writing now (`<blob>.<id>.incomplete`, made after `since`)."""
    total = 0
    try:
        for p in blobs.glob("*.incomplete"):
            st = p.stat()
            if st.st_mtime >= since - 1:
                total += st.st_size
    except OSError:
        pass
    return total


async def _interrupt(proc) -> None:
    """SIGINT to the fetch process group (huggingface_hub then removes its partial file), SIGKILL if it lingers."""
    try:
        os.killpg(proc.pid, signal.SIGINT)
        await asyncio.wait_for(proc.wait(), 10)
    except ProcessLookupError:
        return
    except asyncio.TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        await proc.wait()
