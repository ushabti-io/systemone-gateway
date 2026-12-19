"""Downloads (issue #20). The Hub is mocked, huggingface_hub downloads are stood in for by tests/fixtures/fake_fetch.py,
and router downloads go to tests/fake_upstream.py speaking llama-server's router API. No network, no model."""
import asyncio
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest

from systemone_gateway import downloads, fetch, hub
from systemone_gateway.app import create_app
from systemone_gateway.config import Config
from test_control import Client
from test_gateway import FAKE, free_port

FAKE_FETCH = str(Path(__file__).parent / "fixtures" / "fake_fetch.py")
SHA = "a" * 40
REPO = "org/Kev-4B-MLX"
GGUF = "ggml-org/Kev-4B-GGUF"


def info(repo):
    files = {REPO: ["config.json", "model-00001.safetensors", "model-00002.safetensors", "fail.safetensors",
                    "hang.safetensors"],
             GGUF: ["Kev-4B-Q8_0.gguf", "Kev-4B-Q4_K_M.gguf", "README.md"],
             "ggml-org/bad-GGUF": ["bad-Q8_0.gguf"]}.get(repo)
    if files is None:
        from huggingface_hub import errors
        raise errors.RepositoryNotFoundError("nope", response=httpx.Response(
            404, request=httpx.Request("GET", "https://huggingface.co/x")))
    return NS(id=repo, tags=["mlx"], card_data=None, gated=False, private=False, downloads=1, likes=0,
              pipeline_tag=None, sha=SHA, siblings=[NS(rfilename=f, size=100) for f in files])


class Api:
    def model_info(self, repo, **kw):
        return info(repo)


@pytest.fixture(autouse=True)
def setup(monkeypatch, tmp_path):
    def refuse(self, request, **kw):
        raise AssertionError(f"network call in a test: {request.url}")
    monkeypatch.setattr(httpx.Client, "send", refuse)
    monkeypatch.setattr(hub, "api", lambda: Api())
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(downloads, "FETCH", [sys.executable, FAKE_FETCH])
    monkeypatch.setattr(downloads, "POLL_S", 0.05)
    monkeypatch.setattr(downloads, "free_bytes", lambda p: 100 * 1024 ** 3)
    return tmp_path


@pytest.fixture(scope="module")
def router():
    port = free_port()
    p = subprocess.Popen([sys.executable, FAKE, str(port)], stdout=subprocess.PIPE)
    p.stdout.readline()
    yield f"http://127.0.0.1:{port}"
    p.terminate()
    p.wait()


def app_for(router_url=None):
    ups = {"llama": {"base_url": router_url, "health_path": "/health", "kind": "llama-router"}} if router_url else {}
    models = {"kev": {"backend": "mock"}}
    if router_url:
        models["kev-gguf"] = {"backend": "systemone_http", "upstream": "llama", "upstream_model": "kev-latest"}
    return create_app(Config.model_validate({"upstreams": ups, "models": models}))


async def post(c, path, body):
    return await c.c.post(path, json=body, headers=c.h)


async def wait_state(app, job_id, states, timeout=10):
    for _ in range(int(timeout / 0.05)):
        j = app.state.downloads.get(job_id)
        if j.state in states:
            return j
        await asyncio.sleep(0.05)
    raise AssertionError(f"download {job_id} stayed {app.state.downloads.get(job_id).state}")


def test_router_tag():
    assert downloads.router_tag("Kev-4B-Q8_0.gguf") == "Q8_0"
    assert downloads.router_tag("sub/Kev-4B-Q4_K_M-00001-of-00002.gguf") == "Q4_K_M"
    assert downloads.router_tag("model.IQ4_XS.gguf") == "IQ4_XS"
    assert downloads.router_tag("Kev-4B-bf16.gguf") == "BF16"
    assert downloads.router_tag("model.gguf") is None


async def test_plan_without_confirm_starts_nothing(setup):
    app = app_for()
    async with Client(app) as c:
        r = await post(c, "/admin/api/downloads", {"repo": REPO, "files": ["config.json", "model-00001.safetensors"]})
        assert r.status_code == 200 and r.json()["started"] is False
        plan = r.json()["plan"]
        assert plan["size"] == 200 and plan["todo"] == 200 and plan["revision"] == SHA and plan["enough"]
        assert plan["needs"] == 200 + downloads.MARGIN_BYTES + 10 and plan["cached"] == []
        assert (await c.get("/admin/api/downloads")).json() == {"downloads": []}


async def test_bad_requests_are_refused(setup):
    app = app_for()
    async with Client(app) as c:
        for body, status in [({"repo": REPO}, 422), ({"repo": REPO, "files": ["../etc/passwd"]}, 422),
                             ({"repo": REPO, "files": ["config.json"], "via": "ftp"}, 422),
                             ({"repo": "nobody/none", "files": ["x"]}, 404),
                             ({"repo": "not a repo", "files": ["x"]}, 422),
                             ({"repo": GGUF, "files": ["Kev-4B-Q8_0.gguf"], "via": "router"}, 422)]:
            r = await post(c, "/admin/api/downloads", {**body, "confirm": True})
            assert r.status_code == status, (body, r.text)
        assert app.state.downloads.jobs == {}


async def test_refuses_when_disk_is_short(setup, monkeypatch):
    monkeypatch.setattr(downloads, "free_bytes", lambda p: downloads.MARGIN_BYTES)   # 200 bytes + margin needed
    app = app_for()
    async with Client(app) as c:
        r = await post(c, "/admin/api/downloads", {"repo": REPO, "files": ["config.json", "model-00001.safetensors"],
                                                   "confirm": True})
        assert r.status_code == 507 and "not enough free disk space" in r.json()["detail"]
        assert app.state.downloads.jobs == {}


async def test_hf_download_progress_and_done(setup):
    app = app_for()
    async with Client(app) as c:
        r = await post(c, "/admin/api/downloads", {"repo": REPO, "files": ["config.json", "model-00001.safetensors"],
                                                   "confirm": True})
        assert r.status_code == 200, r.text
        job_id = r.json()["download"]["id"]
        seen = []
        for _ in range(200):
            j = (await c.get("/admin/api/downloads")).json()["downloads"][0]
            seen.append(j["done"])
            if j["state"] == "done":
                break
            await asyncio.sleep(0.02)
        assert j["state"] == "done" and j["done"] == j["todo"] == 200 and j["progress"] == 1.0
        assert j["files_done"] == ["config.json", "model-00001.safetensors"]
        assert any(0 < x < 200 for x in seen)                    # progress was reported on the way
        snap = setup / "hub" / f"models--{REPO.replace('/', '--')}" / "snapshots" / SHA
        assert (snap / "config.json").exists()
        # A second plan sees both files in the cache: nothing left to fetch.
        plan = (await post(c, "/admin/api/downloads", {"repo": REPO, "files": ["config.json"]})).json()["plan"]
        assert plan["cached"] == ["config.json"] and plan["todo"] == 0
        assert job_id == "1"


async def test_hf_download_error_is_reported(setup):
    app = app_for()
    async with Client(app) as c:
        r = await post(c, "/admin/api/downloads", {"repo": REPO, "files": ["fail.safetensors"], "confirm": True})
        j = await wait_state(app, r.json()["download"]["id"], ("failed",))
        assert j.detail == f"{REPO} is gated and HF_TOKEN has no access"


async def test_hf_cancel_stops_the_process_and_resume_fetches_the_rest(setup):
    app = app_for()
    async with Client(app) as c:
        r = await post(c, "/admin/api/downloads", {"repo": REPO, "files": ["config.json", "hang.safetensors"],
                                                   "confirm": True})
        job_id = r.json()["download"]["id"]
        job = app.state.downloads.get(job_id)
        for _ in range(200):
            if "config.json" in job.files_done:
                break
            await asyncio.sleep(0.02)
        proc = job._proc
        assert proc is not None
        r = await c.act(f"/admin/api/downloads/{job_id}/cancel")
        assert r.status_code == 200 and r.json()["state"] == "cancelled"
        assert proc.returncode == 130                            # SIGINT reached it; it cleaned up
        blobs = setup / "hub" / f"models--{REPO.replace('/', '--')}" / "blobs"
        assert not list(blobs.glob("*.incomplete"))
        assert (await c.act(f"/admin/api/downloads/{job_id}/pause")).status_code == 409   # hf jobs cannot pause
        # Resume only fetches what is not in the cache yet (config.json is kept).
        hang = job.files.index("hang.safetensors")
        job.files[hang] = "model-00002.safetensors"             # so the resumed run can finish in the test
        job.sizes["model-00002.safetensors"] = 100
        r = await c.act(f"/admin/api/downloads/{job_id}/resume")
        assert r.status_code == 200
        j = await wait_state(app, job_id, ("done", "failed"))
        assert j.state == "done" and j.files_done == ["config.json", "model-00002.safetensors"]


async def test_one_job_at_a_time_and_cancel_while_queued(setup):
    app = app_for()
    async with Client(app) as c:
        a = (await post(c, "/admin/api/downloads", {"repo": REPO, "files": ["hang.safetensors"],
                                                    "confirm": True})).json()["download"]["id"]
        b = (await post(c, "/admin/api/downloads", {"repo": REPO, "files": ["config.json"],
                                                    "confirm": True})).json()["download"]["id"]
        await wait_state(app, a, ("running",))
        await asyncio.sleep(0.2)
        assert app.state.downloads.get(b).state == "queued"
        dup = await post(c, "/admin/api/downloads", {"repo": REPO, "files": ["config.json"], "confirm": True})
        assert dup.status_code == 409
        assert (await c.act(f"/admin/api/downloads/{b}/cancel")).json()["state"] in ("queued", "cancelled")
        await c.act(f"/admin/api/downloads/{a}/cancel")
        assert (await wait_state(app, b, ("cancelled",))).state == "cancelled"
        assert app.state.downloads.get(a).state == "cancelled"


async def test_close_stops_running_fetch(setup):
    app = app_for()
    async with Client(app) as c:
        r = await post(c, "/admin/api/downloads", {"repo": REPO, "files": ["hang.safetensors"], "confirm": True})
        job = await wait_state(app, r.json()["download"]["id"], ("running",))
        for _ in range(100):
            if job._proc is not None:
                break
            await asyncio.sleep(0.02)
        pid = job._proc.pid
        await app.state.downloads.close()
        with pytest.raises(ProcessLookupError):
            os.killpg(pid, 0)
        assert job.state == "cancelled"


async def test_router_download_uses_the_router_api(setup, router):
    app = app_for(router)
    async with Client(app) as c:
        r = await post(c, "/admin/api/downloads", {"repo": GGUF, "files": ["Kev-4B-Q8_0.gguf"], "via": "router",
                                                   "confirm": True})
        assert r.status_code == 200, r.text
        d = r.json()["download"]
        assert d["model"] == f"{GGUF}:Q8_0" and d["upstream"] == "llama"
        j = await wait_state(app, d["id"], ("done", "failed"))
        assert j.state == "done" and j.done == j.todo == 400       # sizes as the router reported them


async def test_router_pause_resume_cancel(setup, router):
    app = app_for(router)
    async with Client(app) as c:
        r = await post(c, "/admin/api/downloads", {"repo": GGUF, "files": ["Kev-4B-Q4_K_M.gguf"], "via": "router",
                                                   "upstream": "llama", "confirm": True})
        job_id = r.json()["download"]["id"]
        model = r.json()["download"]["model"]
        # make the fake router's download never finish, so pause, resume and cancel act on a running one
        app.state.downloads.get(job_id).model = model.replace("Q4_K_M", "Q4_K_M-slow")
        job = await wait_state(app, job_id, ("running",))
        for _ in range(100):                                       # byte counts come from /models/sse only
            if job.done:
                break
            await asyncio.sleep(0.02)
        assert 0 < job.done < 400 and job.todo == 400
        r = await c.act(f"/admin/api/downloads/{job_id}/pause")
        assert r.status_code == 200 and r.json()["state"] == "paused"
        r = await c.act(f"/admin/api/downloads/{job_id}/resume")
        assert r.status_code == 200
        await wait_state(app, job_id, ("running",))
        await asyncio.sleep(0.2)
        r = await c.act(f"/admin/api/downloads/{job_id}/cancel")
        assert r.json()["state"] == "cancelled"
        async with httpx.AsyncClient() as raw:
            ids = [m["id"] for m in (await raw.get(f"{router}/models")).json()["data"]]
        assert app.state.downloads.get(job_id).model not in ids    # DELETE /models dropped it


async def test_router_plan_counts_files_already_in_the_hf_cache(setup, router):
    snap = setup / "hub" / f"models--{GGUF.replace('/', '--')}" / "snapshots" / SHA
    snap.mkdir(parents=True)
    (snap / "Kev-4B-Q8_0.gguf").write_bytes(b"x" * 100)
    app = app_for(router)
    async with Client(app) as c:
        plan = (await post(c, "/admin/api/downloads", {"repo": GGUF, "files": ["Kev-4B-Q8_0.gguf"],
                                                       "via": "router"})).json()["plan"]
    assert plan["cached"] == ["Kev-4B-Q8_0.gguf"] and plan["todo"] == 0 and plan["model"] == f"{GGUF}:Q8_0"


async def test_router_failures(setup, router):
    app = app_for(router)
    async with Client(app) as c:
        # mixed quants are not one router model
        r = await post(c, "/admin/api/downloads", {"repo": GGUF, "files": ["Kev-4B-Q8_0.gguf", "Kev-4B-Q4_K_M.gguf"],
                                                   "via": "router", "confirm": True})
        assert r.status_code == 422
        r = await post(c, "/admin/api/downloads", {"repo": GGUF, "files": ["README.md"], "via": "router",
                                                   "confirm": True})
        assert r.status_code == 422
        r = await post(c, "/admin/api/downloads", {"repo": GGUF, "files": ["Kev-4B-Q8_0.gguf"], "via": "router",
                                                   "confirm": True})
        job = app.state.downloads.get(r.json()["download"]["id"])
        job.model = f"{GGUF}:Q8_0-fail"                          # the fake router drops it after one list
        j = await wait_state(app, job.id, ("done", "failed"))
        assert j.state == "failed" and "dropped" in j.detail


async def test_router_refusal_is_reported(setup, router):
    app = app_for(router)
    async with Client(app) as c:
        r = await post(c, "/admin/api/downloads", {"repo": "ggml-org/bad-GGUF", "files": ["bad-Q8_0.gguf"],
                                                   "via": "router", "confirm": True})
        j = await wait_state(app, r.json()["download"]["id"], ("failed", "done"))
        assert j.state == "failed" and "answered 400: model validation failed" in j.detail


async def test_posts_need_csrf(setup):
    app = app_for()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8700") as c:
        r = await c.post("/admin/api/downloads", json={"repo": REPO, "files": ["config.json"], "confirm": True})
        assert r.status_code == 403
        r = await c.post("/ui/actions/downloads", data={"repo": REPO, "files": "config.json"})
        assert r.status_code == 403
    assert app.state.downloads.jobs == {}


async def test_dashboard_page_buttons_and_rows(setup):
    app = app_for()
    async with Client(app) as c:
        page = (await c.get("/ui/downloads")).text
        assert 'hx-get="/ui/partials/downloads"' in page and "every 2s" in page
        assert "No downloads" in (await c.get("/ui/partials/downloads")).text
        r = await c.c.post("/ui/actions/downloads", headers=c.h,
                           data={"repo": REPO, "files": "config.json\nmodel-00001.safetensors", "via": "hf"})
        assert r.status_code == 200 and "download 1" in r.text and r.headers["hx-trigger"] == "downloads-changed"
        job = await wait_state(app, "1", ("done",))
        assert job.files == ["config.json", "model-00001.safetensors"]
        rows = (await c.get("/ui/partials/downloads")).text
        assert REPO in rows and "done" in rows and "<progress" in rows
        r = await c.c.post("/ui/actions/downloads/1/cancel", headers=c.h)
        assert "already done" in r.text
        r = await c.c.post("/ui/actions/downloads/1/explode", headers=c.h)
        assert "unknown action" in r.text


async def test_hf_model_page_offers_download_and_router_buttons(setup, router, monkeypatch):
    monkeypatch.setattr(hub, "readme", lambda repo: "")
    app = app_for(router)
    async with Client(app) as c:
        html = (await c.get(f"/ui/partials/hf/model?repo={GGUF}")).text
        mlx = (await c.get(f"/ui/partials/hf/model?repo={REPO}")).text
    assert html.count('hx-post="/ui/actions/downloads"') == 4         # two quants: hf and via llama each
    assert 'name="upstream" value="llama"' in html and "Free disk space" in html
    # safetensors weights are downloaded with the config and tokenizer files they need to load
    assert 'value="model-00001.safetensors\n' in mlx and "\nconfig.json" in mlx and "via llama" not in mlx


def test_fetch_main_reports_each_file_and_maps_errors(monkeypatch, capsys):
    calls = []

    def fake_download(repo, f, **kw):
        calls.append((repo, f, kw))
        if f == "gated.bin":
            from huggingface_hub import errors
            raise errors.GatedRepoError("gated", response=httpx.Response(
                403, request=httpx.Request("GET", "https://huggingface.co/x")))
        return f"/cache/{f}"

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setenv("HF_TOKEN", "hf_secret_token")
    assert fetch.main(["org/x", SHA, "a.bin", "gated.bin", "never.bin"]) == 1
    out = capsys.readouterr().out
    assert '{"file": "a.bin", "done": true}' in out and '"status": 403' in out
    assert "hf_secret_token" not in out
    assert [f for _, f, _ in calls] == ["a.bin", "gated.bin"] and calls[0][2]["revision"] == SHA
    assert calls[0][2]["token"] == "hf_secret_token"                  # from the environment, not argv
    assert fetch.main(["org/x"]) == 2
