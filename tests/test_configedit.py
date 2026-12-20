"""Config editor (issue #21): view models.yaml and add models to it. Only mock models and stubs, no real model."""
import os

import pytest

from test_control import LOCAL, Client
from test_reload import REQ, app_from
from systemone_gateway import configedit

FILE = """\
# Models for this gateway. This comment must survive an edit.
server:
  log_dir: ""
upstreams:
  llama:                      # the router
    base_url: http://127.0.0.1:9
    kind: llama-router
models:
  a:
    backend: mock             # a toy
"""


@pytest.fixture
def cfgfile(tmp_path):
    f = tmp_path / "models.yaml"
    f.write_text(FILE)
    return f


async def add(c, body):
    return await c.c.post("/admin/api/config/models", json=body, headers=c.h)


async def test_read_shows_raw_and_parsed(cfgfile):
    app = app_from(cfgfile)
    async with Client(app) as c:
        r = (await c.get("/admin/api/config")).json()
    assert r["raw"] == FILE and r["parsed"]["models"] == {"a": {"backend": "mock"}}
    assert r["sha"] == configedit.digest(FILE) and r["secrets"] == [] and not r["redacted"]


async def test_add_model_keeps_comments_writes_backup_and_reloads(cfgfile):
    app = app_from(cfgfile)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            base = (await c.get("/admin/api/config")).json()["sha"]
            r = await add(c, {"name": "b", "backend": "mock", "license": "apache-2.0", "large": True, "base": base})
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["reload"]["models"]["added"] == ["b"]
            # answers without a restart
            assert (await c.c.post("/v1/systemone", json={**REQ, "model": "b"})).status_code == 200
    text = cfgfile.read_text()
    assert "# Models for this gateway. This comment must survive an edit." in text
    assert "# the router" in text and "# a toy" in text
    assert "  b:\n    backend: mock\n    large: true\n    license: apache-2.0\n" in text
    assert (cfgfile.parent / "models.yaml.bak").read_text() == FILE
    assert not [p for p in os.listdir(cfgfile.parent) if p.endswith(".tmp")]


async def test_router_gguf_add_gives_a_preset_hint(cfgfile):
    app = app_from(cfgfile)
    async with Client(app) as c:
        r = await add(c, {"name": "kev-q8_0", "backend": "systemone_http", "upstream": "llama",
                          "upstream_model": "ggml-org/Kev-4B-GGUF:Q8_0", "reload": False})
    assert r.status_code == 200, r.text
    assert "no preset entry is needed" in r.json()["preset"] and "reload" not in r.json()


@pytest.mark.parametrize("body,status,words", [
    ({"name": "b", "backend": "nope"}, 422, "unknown backend"),                 # the validation error comes back
    ({"name": "b", "backend": "systemone_http"}, 422, "needs `upstream` or `base_url`"),
    ({"name": "b", "backend": "systemone_http", "upstream": "missing"}, 422, "not in upstreams"),
    ({"name": "a", "backend": "mock"}, 409, "already in the file"),
    ({"name": "../x\n", "backend": "mock"}, 422, "name:"),
    ({"name": "b", "backend": "mock", "launch": {"command": ["sh"]}}, 422, "not settable here: launch"),
    ({"name": "b", "backend": "mock", "description": "hf_" + "a" * 34}, 422, "looks like a secret"),
    ({"name": "b", "backend": "mock", "base": "0" * 64}, 409, "changed since it was read"),
])
async def test_bad_additions_change_nothing(cfgfile, body, status, words):
    app = app_from(cfgfile)
    async with Client(app) as c:
        r = await add(c, body)
    assert r.status_code == status and words in r.json()["detail"], r.text
    assert "hf_aaaa" not in r.text                                           # never echoed back
    assert cfgfile.read_text() == FILE and not (cfgfile.parent / "models.yaml.bak").exists()


SECRET_FILE = FILE.replace("    kind: llama-router\n", "    kind: llama-router\n    launch:\n      command: [llama-server, "
                           "--api-key, sekrit-value-123]\n      env: {HF_TOKEN: plainvalue}\n")


async def test_secrets_in_the_file_are_redacted_and_block_saving(cfgfile):
    cfgfile.write_text(SECRET_FILE)
    app = app_from(cfgfile)
    async with Client(app) as c:
        r = await c.get("/admin/api/config")
        assert "sekrit-value-123" not in r.text and "plainvalue" not in r.text
        body = r.json()
        assert body["redacted"] and set(body["secrets"]) == {"upstreams.llama.launch.command[2]",
                                                             "upstreams.llama.launch.env.HF_TOKEN"}
        assert body["parsed"]["upstreams"]["llama"]["launch"]["env"]["HF_TOKEN"] == configedit.REDACTED
        assert "HF_TOKEN: " + configedit.REDACTED in body["raw"]                   # shown, with the value replaced
        page = await c.get("/ui/config")
        assert "sekrit-value-123" not in page.text and "looks like a secret" in page.text
        r = await add(c, {"name": "b", "backend": "mock"})
    assert r.status_code == 422 and "looks like a secret" in r.json()["detail"]
    assert "sekrit" not in r.text and cfgfile.read_text() == SECRET_FILE


def test_secret_detection():
    assert configedit.secrets({"token_env": "HF_TOKEN", "options": {"tokenizer": "x", "max_tokens": "8"}}) == []
    assert configedit.secrets({"a": ["--token=abc"], "b": "Bearer abcdefghijklmnopqrstu"}) == ["a[0]", "b"]
    assert configedit.secrets({"env": {"OPENAI_API_KEY": "x"}}) == ["env.OPENAI_API_KEY"]


async def test_symlinked_file_stays_a_link(tmp_path):
    real = tmp_path / "real.yaml"
    real.write_text(FILE)
    link = tmp_path / "models.yaml"
    link.symlink_to(real)
    app = app_from(link)
    async with Client(app) as c:
        assert (await add(c, {"name": "b", "backend": "mock", "reload": False})).status_code == 200
    assert link.is_symlink() and "  b:\n" in real.read_text()


async def test_config_page_prefills_from_a_download(cfgfile):
    app = app_from(cfgfile)
    async with Client(app) as c:
        r = await c.get("/ui/config?repo=ggml-org/Kev-4B-GGUF&via=router&upstream=llama&file=Kev-4B-Q8_0.gguf")
        assert r.status_code == 200
        assert 'value="kev-4b-q8_0"' in r.text and 'value="ggml-org/Kev-4B-GGUF:Q8_0"' in r.text
        assert '<option value="llama" selected>' in r.text and "# a toy" in r.text
        # the form posts through the guard like every dashboard action
        r = await c.c.post("/ui/actions/config/models", data={"name": "c", "backend": "mock", "large": "on"},
                           headers=c.h)
        assert r.status_code == 200 and "saved to" in r.text and "added c" in r.text
        assert (await c.c.post("/ui/actions/config/models", data={"name": "d", "backend": "mock"},
                               headers={"origin": LOCAL})).status_code == 403        # no CSRF token
    assert "  c:\n    backend: mock\n    large: true\n" in cfgfile.read_text()


async def test_no_config_file_is_409():
    from systemone_gateway.app import create_app
    from systemone_gateway.config import Config
    app = create_app(Config.model_validate({"models": {"a": {"backend": "mock"}}}), api_key="")
    async with Client(app) as c:
        assert (await c.get("/admin/api/config")).status_code == 409
        assert (await add(c, {"name": "b", "backend": "mock"})).status_code == 409


async def test_unparsable_file_is_not_shown(cfgfile):
    # a syntax error right after a secret: without a parse nothing can be redacted, so nothing is shown
    app = app_from(cfgfile)
    cfgfile.write_text(SECRET_FILE + "  broken: [\n")              # edited after the gateway started
    async with Client(app) as c:
        r = await c.get("/admin/api/config")
        page = await c.get("/ui/config")
        added = await add(c, {"name": "b", "backend": "mock"})
    body = r.json()
    assert body["raw"] is None and body["parsed"] is None and body["error"].startswith("line ")
    for text in (r.text, page.text, added.text):
        assert "sekrit-value-123" not in text and "plainvalue" not in text
    assert added.status_code == 422 and "not valid YAML" in added.json()["detail"]


async def test_form_gets_the_new_base_after_each_addition(cfgfile):
    import re
    app = app_from(cfgfile)
    async with Client(app) as c:
        page = (await c.get("/ui/config")).text
        base = re.search(r'id="config-base" value="([0-9a-f]+)"', page).group(1)
        for name in ("b", "c"):
            r = await c.c.post("/ui/actions/config/models", data={"name": name, "backend": "mock", "base": base},
                               headers=c.h)
            assert "saved to" in r.text, r.text
            base = re.search(r'id="config-base" value="([0-9a-f]+)" hx-swap-oob="true"', r.text).group(1)
        assert base == configedit.digest(cfgfile.read_text())


@pytest.mark.parametrize("value", ["'zq''xv-wk'", '"zq\\x78v-wk"', ">-\n          zqxv\n          wkpart"])
async def test_secret_whose_source_differs_from_its_value_withholds_raw(cfgfile, value):
    cfgfile.write_text(FILE.replace("    kind: llama-router\n",
                                    f"    kind: llama-router\n    launch:\n      command: [x]\n      env:\n"
                                    f"        API_KEY: {value}\n"))
    app = app_from(cfgfile)
    async with Client(app) as c:
        r = await c.get("/admin/api/config")
        page = await c.get("/ui/config")
    body = r.json()
    # redacted in the source where the line can be read, else the text is withheld (the folded form)
    assert body["raw"] is None or "API_KEY: " + configedit.REDACTED in body["raw"]
    assert body["parsed"]["upstreams"]["llama"]["launch"]["env"]["API_KEY"] == configedit.REDACTED
    for word in ("zqxv", "zq\\x78v", "zq''xv", "xv-wk", "wkpart"):     # decoded value and source spellings
        assert word not in r.text.replace(str(cfgfile), "") and word not in page.text.replace(str(cfgfile), "")
    assert body["raw"] is not None or "cannot be redacted reliably" in page.text


async def test_secrets_in_comments_are_redacted(cfgfile):
    cfgfile.write_text(FILE + "# old setting, moved to the environment:\n#   HF_TOKEN: commentedvalue1\n"
                       "# command: [llama-server, --api-key, commentedvalue2]\n# sk-" + "c" * 24 + "\n")
    app = app_from(cfgfile)
    async with Client(app) as c:
        r = await c.get("/admin/api/config")
        page = await c.get("/ui/config")
    raw = r.json()["raw"]
    assert raw is not None and "#   HF_TOKEN: " + configedit.REDACTED in raw
    for text in (r.text, page.text):
        assert "commentedvalue" not in text and "c" * 24 not in text
