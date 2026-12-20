"""Hugging Face browser (issue #19). The Hub is mocked: no network."""
from types import SimpleNamespace as NS

import httpx
import pytest
from huggingface_hub import errors

from test_control import Client
from systemone_gateway import hub
from systemone_gateway.app import create_app
from systemone_gateway.config import Config

GB = 1024 ** 3
CARD = """---
license: apache-2.0
---
# Kev 4B

<script>alert("x")</script> <img src=x onerror=alert(1)>
[click](javascript:alert(1)) and [docs](https://example.org/doc)
"""


def info(repo="ggml-org/Kev-4B-GGUF", **kw):
    siblings = kw.pop("siblings", [NS(rfilename="README.md", size=2000),
                                   NS(rfilename="Kev-4B-Q8_0.gguf", size=4 * GB),
                                   NS(rfilename="Kev-4B-F16-00001-of-00002.gguf", size=40 * GB),
                                   NS(rfilename="Kev-4B-F16-00002-of-00002.gguf", size=40 * GB)])
    base = dict(id=repo, tags=["gguf", "license:mit"], card_data={"license": "apache-2.0"}, gated=False,
                private=False, downloads=10, likes=2, pipeline_tag="text-classification", sha="abc", siblings=siblings)
    return NS(**{**base, **kw})


class FakeApi:
    calls = []

    def __init__(self, models=None, raise_=None):
        self.models, self.raise_ = models or {}, raise_

    def list_models(self, **kw):
        FakeApi.calls.append(("list", kw))
        if self.raise_:
            raise self.raise_
        return [info("ggml-org/Kev-4B-GGUF"), info("x/y", tags=["mlx"], gated="manual")]

    def model_info(self, repo, **kw):
        FakeApi.calls.append(("info", repo, kw))
        if self.raise_:
            raise self.raise_
        return self.models.get(repo) or info(repo)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """huggingface_hub uses a sync httpx client; any real request here fails the test instead of leaving."""
    def refuse(self, request, **kw):
        raise AssertionError(f"network call in a test: {request.url}")
    monkeypatch.setattr(httpx.Client, "send", refuse)


@pytest.fixture
def fake(monkeypatch):
    FakeApi.calls = []
    state = {"api": FakeApi(), "readme": CARD}
    monkeypatch.setattr(hub, "api", lambda: state["api"])
    monkeypatch.setattr(hub, "readme", lambda repo: state["readme"])
    monkeypatch.setattr(hub, "memory_bytes", lambda: 64 * GB)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return state


def resp(status):
    return httpx.Response(status, request=httpx.Request("GET", "https://huggingface.co/x"))


def test_search_passes_format_and_decision_terms(fake):
    rows = hub.search("kev", "gguf", decision=True, limit=5)
    assert [r["id"] for r in rows] == ["ggml-org/Kev-4B-GGUF", "x/y"]
    assert rows[0]["formats"] == ["gguf"] and rows[0]["license"] == "mit" and rows[1]["gated"] is True
    _, kw = FakeApi.calls[0]
    assert kw["search"] == "kev" and kw["filter"] == ["gguf", "decision-model"] and kw["limit"] == 5
    hub.search("", "", decision=True)
    _, kw = FakeApi.calls[-1]
    assert kw["search"] is None and kw["filter"] == ["decision-model"]
    with pytest.raises(hub.HubError) as e:
        hub.search("", "onnx")
    assert e.value.status == 422


def test_model_files_weight_sets_fit_and_license(fake):
    m = hub.model("ggml-org/Kev-4B-GGUF")
    assert m["license"] == "apache-2.0"                       # card data wins over the tag
    w = {s["name"]: s for s in m["weights"]}
    assert set(w) == {"Kev-4B-Q8_0.gguf", "Kev-4B-F16.gguf"}            # split parts are one set
    assert w["Kev-4B-F16.gguf"]["size"] == 80 * GB and len(w["Kev-4B-F16.gguf"]["files"]) == 2
    assert w["Kev-4B-Q8_0.gguf"]["fit"]["fits"] is True and w["Kev-4B-F16.gguf"]["fit"]["fits"] is False
    assert w["Kev-4B-Q8_0.gguf"]["fit"]["estimate"] is True and w["Kev-4B-Q8_0.gguf"]["fit"]["budget"] == 48 * GB
    assert FakeApi.calls[0][2]["files_metadata"] is True


def test_card_is_sanitized(fake):
    html = hub.model("ggml-org/Kev-4B-GGUF")["card_html"]
    assert "<script" not in html and "onerror=alert" not in html.replace("&lt;img src=x onerror=alert(1)&gt;", "")
    assert "&lt;script&gt;" in html                           # shown as text, not run
    assert 'href="javascript:' not in html and 'href="https://example.org/doc"' in html
    assert "license: apache-2.0" not in html and "<h1>Kev 4B</h1>" in html


def test_safetensors_repos_are_one_set_and_unknown_memory(fake, monkeypatch):
    fake["api"] = FakeApi({"o/m": info("o/m", siblings=[NS(rfilename="model-00001-of-00002.safetensors", size=GB),
                                                          NS(rfilename="model-00002-of-00002.safetensors", size=GB),
                                                          NS(rfilename="config.json", size=1000),
                                                          NS(rfilename="tokenizer.json", size=3000),
                                                          NS(rfilename="knowline_server.py", size=500),
                                                          NS(rfilename="README.md", size=10),
                                                          NS(rfilename="logo.png", size=10)])})
    monkeypatch.setattr(hub, "memory_bytes", lambda: None)
    [s] = hub.model("o/m", card=False)["weights"]
    assert s["format"] == "safetensors" and s["size"] == 2 * GB + 4500 and s["fit"]["fits"] is None
    # an MLX or transformers model needs them; runtimes such as KnowLine load code from the snapshot
    assert s["support"] == ["config.json", "tokenizer.json", "knowline_server.py"]


@pytest.mark.parametrize("exc,status,words", [
    (errors.GatedRepoError("gated", response=resp(401)), 403, "set HF_TOKEN"),
    (errors.RepositoryNotFoundError("nope", response=resp(404)), 404, "not found"),
    (httpx.ConnectError("no route"), 502, "could not be reached"),
])
def test_hub_errors_become_clear_messages(fake, exc, status, words):
    fake["api"] = FakeApi(raise_=exc)
    with pytest.raises(hub.HubError) as e:
        hub.model("org/gated")
    assert e.value.status == status and words in e.value.detail


def test_gated_with_token_says_no_access(fake, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_not_a_real_token")
    fake["api"] = FakeApi(raise_=errors.GatedRepoError("gated", response=resp(403)))
    with pytest.raises(hub.HubError) as e:
        hub.model("org/gated")
    assert "has no access" in e.value.detail and "hf_test" not in e.value.detail


def test_token_comes_only_from_the_environment(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert hub.token() is False                               # never a token saved by `hf auth login`
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    assert hub.token() == "hf_x"


def test_readme_stops_reading_at_the_limit(monkeypatch):
    read = []

    class Resp:
        status_code = 200

        def iter_bytes(self):
            while True:                                   # an endless card
                read.append(1)
                yield "é".encode() * 5000                # 10 000 bytes, two per character

    class Stream:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return Resp()

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(hub.httpx, "stream", Stream)
    text = hub.readme("org/big")
    assert len(text.encode()) <= hub.MAX_CARD and len(read) == hub.MAX_CARD // 10000
    Resp.status_code = 404
    assert hub.readme("org/none") == ""
    Resp.status_code = 403
    with pytest.raises(hub.HubError) as e:
        hub.readme("org/gated")
    assert e.value.status == 403


def test_repo_names_are_checked(fake):
    for bad in ("../etc", "a/b/c", "nohash", "a/b?c", "org/foo--bar", "org/-x", "org/x.", "o/" + "x" * 100):
        with pytest.raises(hub.HubError) as e:
            hub.model(bad)
        assert e.value.status == 422


def app():
    return create_app(Config.model_validate({"server": {"log_dir": ""}, "models": {"mock": {"backend": "mock"}}}),
                      api_key="")


async def test_admin_api_and_pages(fake, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value_for_test")
    a = app()
    async with Client(a) as c:
        r = await c.get("/admin/api/hf/search?q=kev&format=gguf")
        assert r.status_code == 200 and r.json()["token"] is True and len(r.json()["results"]) == 2
        r = await c.get("/admin/api/hf/models/ggml-org/Kev-4B-GGUF")
        assert r.status_code == 200 and r.json()["id"] == "ggml-org/Kev-4B-GGUF"
        assert (await c.get("/admin/api/hf/search?format=onnx")).status_code == 422
        assert (await c.get("/admin/api/hf/models/org/foo--bar")).status_code == 422     # the Hub client's rule
        page = (await c.get("/ui/hf")).text
        assert "ggml-org/Kev-9B-GGUF" in page and "HF_TOKEN</code> is set" in page   # known repos from presets
        part = (await c.get("/ui/partials/hf/search?q=kev")).text
        assert "x/y" in part and "gated" in part
        part = (await c.get("/ui/partials/hf/model?repo=ggml-org/Kev-4B-GGUF")).text
        assert "<h1>Kev 4B</h1>" in part and "<script>" not in part and "&lt;script&gt;" in part
        assert "apache-2.0" in part and "yes, about" in part and "no, about" in part
        for body in (r.text, page, part):
            assert "hf_secret_value_for_test" not in body
        fake["api"] = FakeApi(raise_=errors.GatedRepoError("gated", response=resp(401)))
        part = (await c.get("/ui/partials/hf/model?repo=org/gated")).text
        assert "gated" in part and 'class="result warn"' in part


def test_readme_statuses(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    seen = {}

    from contextlib import contextmanager

    @contextmanager
    def stream(method, url, headers=None, **kw):
        seen.update(url=url, headers=headers)
        yield httpx.Response(seen["status"], text="# card", request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "stream", stream)
    seen["status"] = 200
    assert hub.readme("o/m") == "# card"
    assert seen["url"].endswith("/o/m/resolve/main/README.md") and "authorization" not in {
        k.lower() for k in seen["headers"]}                     # no token when HF_TOKEN is unset
    seen["status"] = 404
    assert hub.readme("o/m") == ""
    seen["status"] = 401
    with pytest.raises(hub.HubError) as e:
        hub.readme("o/m")
    assert e.value.status == 403


def test_api_client_builds_without_a_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert hub.api().token is False
