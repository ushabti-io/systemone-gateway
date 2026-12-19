"""Check from the dashboard (issue #23): the canned request of `systemone-gateway check`, run in-process.
The upstream is tests/fake_upstream.py, not a model."""
import sys

import httpx

from test_control import LOCAL, Client
from test_gateway import FAKE, free_port
from systemone_gateway.app import create_app
from systemone_gateway.config import Config


def make(api_key=""):
    up = free_port()
    launch = {"command": [sys.executable, FAKE, str(up)], "startup_timeout_s": 20}
    return create_app(Config.model_validate({"models": {
        "mock": {"backend": "mock"},
        "kev": {"backend": "systemone_http", "upstream": "fake"},
        "gone": {"backend": "systemone_http", "upstream": "fake", "upstream_model": "absent"},
        "text": {"backend": "systemone_http", "upstream": "fake", "upstream_model": "textmodel"},
        "dead": {"backend": "systemone_http", "base_url": f"http://127.0.0.1:{free_port()}", "request_timeout_s": 2},
    }, "upstreams": {"fake": {"base_url": f"http://127.0.0.1:{up}", "launch": launch}},
        "server": {"log_dir": ""}}), api_key=api_key)


async def test_check_all_matches_the_cli_classification():
    app = make()
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            r = await c.act("/admin/api/check")
            assert r.status_code == 200, r.text
            body = r.json()
            got = {x["model"]: x["result"] for x in body["results"]}
            assert got == {"mock": "ok", "kev": "ok", "gone": "missing", "text": "rejected", "dead": "down"}
            assert [x["model"] for x in body["results"]] == ["mock", "kev", "gone", "text", "dead"]  # config order
            assert body["counts"] == {"ok": 2, "missing": 1, "down": 1, "rejected": 1, "error": 0}
            kev = next(x for x in body["results"] if x["model"] == "kev")
            assert kev["answer"]["team"] == "billing" and "note" not in kev
            mock = next(x for x in body["results"] if x["model"] == "mock")
            assert "note" not in mock                            # mock answers are arbitrary, as in the CLI
            # It went through /v1/systemone, so recent requests has it like any other client's request.
            seen = (await c.get("/admin/api/requests?model=kev")).json()["requests"]
            assert seen and seen[0]["status"] == 200


async def test_check_one_model_and_unknown_model():
    app = make()
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            r = await c.act("/admin/api/check/mock")
            assert r.status_code == 200
            assert [x["model"] for x in r.json()["results"]] == ["mock"]
            assert r.json()["results"][0]["result"] == "ok"
            r = await c.act("/admin/api/check/nope")
            assert r.status_code == 404 and "nope" in r.json()["detail"]


async def test_second_check_while_one_runs_is_refused():
    app = make()
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            async with app.state.check_lock:                     # a check is running
                r = await c.act("/admin/api/check/mock")
                assert r.status_code == 409 and "already running" in r.json()["detail"]
                r = await c.act("/ui/actions/check")
                assert r.status_code == 200 and "already running" in r.text and 'class="result warn"' in r.text


async def test_check_needs_csrf_and_key_but_passes_the_key_to_v1():
    app = make(api_key="s3cret")
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=LOCAL) as c:
            assert (await c.post("/admin/api/check/mock")).status_code == 401
            r = await c.post("/admin/api/check/mock", headers={"authorization": "Bearer s3cret"})
            assert r.status_code == 200 and r.json()["results"][0]["result"] == "ok"    # /v1 accepted the key
            assert (await c.post("/v1/systemone", json={"model": "mock"})).status_code == 401   # still guarded
    app = make()
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=LOCAL) as c:
            await c.get("/admin/api/csrf")
            r = await c.post("/ui/actions/check/mock", headers={"origin": LOCAL})       # no CSRF header
            assert r.status_code == 403


async def test_models_page_has_check_buttons_and_results_render():
    app = make()
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            page = (await c.get("/ui/models")).text
            assert 'hx-post="/ui/actions/check"' in page and 'hx-post="/ui/actions/check/kev"' in page
            r = await c.act("/ui/actions/check/gone")
            assert r.status_code == 200 and r.headers["hx-trigger"] == "status-changed"
            assert "<td>gone</td>" in r.text and "missing" in r.text and "absent" in r.text
            assert "<p class=\"note\">1 missing</p>" in r.text                 # no dangling separator


async def test_model_name_with_a_slash():
    app = create_app(Config.model_validate({"models": {"org/model": {"backend": "mock"}},
                                            "server": {"log_dir": ""}}), api_key="")
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            r = await c.act("/admin/api/check/org/model")
            assert r.status_code == 200 and r.json()["results"][0]["model"] == "org/model"
            assert 'hx-post="/ui/actions/check/org/model"' in (await c.get("/ui/models")).text
            r = await c.act("/ui/actions/check/org/model")
            assert r.status_code == 200 and "<td>org/model</td>" in r.text and "1 ok" in r.text


def test_counts_line_skips_zeros_without_a_dangling_comma():
    from systemone_gateway.dashboard import templates
    html = templates.get_template("check_results.html").render(
        results=[], counts={"ok": 2, "missing": 1, "down": 0, "rejected": 0, "error": 0})
    assert '<p class="note">2 ok, 1 missing</p>' in html


async def test_a_backend_that_raises_is_one_row_not_a_lost_run():
    app = make()
    async def boom(req):
        raise RuntimeError("backend bug")
    async with app.router.lifespan_context(app):
        app.state.registry["mock"].decide = boom
        async with Client(app) as c:
            r = await c.act("/admin/api/check")
            assert r.status_code == 200, r.text
            got = {x["model"]: x for x in r.json()["results"]}
            assert got["mock"]["result"] == "rejected" and got["mock"]["status"] == 500
            assert got["kev"]["result"] == "ok" and len(got) == 5
