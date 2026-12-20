"""Admin API (/admin/api/*) and dashboard pages (/ui/*), behind a local-only guard. See SPEC 3.4.

Binding to 127.0.0.1 does not keep these routes local on its own: any page open in the user's browser can send
requests to localhost (CSRF), and DNS rebinding can give a remote page a hostname that resolves to 127.0.0.1.
So every request here must pass:

1. Host allow-list: the Host header names a loopback host or the configured bind host. Stops DNS rebinding, whose
   requests carry the attacker's hostname.
2. For POST, PUT, PATCH and DELETE: when the browser sends an `Origin` it must be an allowed host, and the
   `X-CSRF-Token` header must equal the `sog_csrf` cookie (double submit). A cross-site page can neither read the
   cookie nor set a custom header without a CORS preflight, which this app never grants.
3. When `SYSTEMONE_GATEWAY_API_KEY` is set: `Authorization: Bearer <key>` or the session cookie set by
   POST /admin/api/login. A request with a valid Bearer key skips the CSRF check (browsers never add it on their
   own).
4. The dashboard is off when the gateway binds to a non-loopback address and no API key is set.

Responses never contain secrets: upstream tokens are reported only as the env var name and whether it is set.
"""
import asyncio
import hashlib
import hmac
import logging
import ipaddress
import json
import secrets
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from .config import Config
from .logs import log

CSRF_COOKIE = "sog_csrf"
CSRF_HEADER = "x-csrf-token"
SESSION_COOKIE = "sog_session"
LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1"}
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
SECURITY_HEADERS = {
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "same-origin",
    "content-security-policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
}


def is_loopback(host: str) -> bool:
    host = host.strip("[]")
    if host in LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def dashboard_enabled(cfg: Config, api_key: str | None) -> tuple[bool, str]:
    """(enabled, reason). `server.dashboard` false turns it off; a non-loopback bind needs an API key."""
    if cfg.server.dashboard is False:
        return False, "turned off (server.dashboard: false or --no-dashboard)"
    if not is_loopback(cfg.server.host) and not api_key:
        return False, (f"off because the gateway binds to {cfg.server.host}, which is not loopback, and "
                       "SYSTEMONE_GATEWAY_API_KEY is not set")
    return True, "on"


def _hostname(host_header: str) -> str:
    """'127.0.0.1:8700' -> '127.0.0.1', '[::1]:8700' -> '::1', 'localhost' -> 'localhost'."""
    h = host_header.strip().lower()
    if h.startswith("["):
        return h[1:h.find("]")] if "]" in h else h
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


class Guard:
    def __init__(self, cfg: Config, api_key: str | None):
        self.api_key = api_key or None
        self.allowed_hosts = set(LOOPBACK_NAMES)
        bind = cfg.server.host.strip("[]").lower()
        if bind not in ("0.0.0.0", "::"):
            self.allowed_hosts.add(bind)
        self.allowed_hosts |= {h.lower() for h in cfg.server.allowed_hosts}
        self.session_value = (hmac.new(self.api_key.encode(), b"systemone-gateway dashboard session",
                                       hashlib.sha256).hexdigest() if self.api_key else None)

    def host_ok(self, request: Request) -> bool:
        return _hostname(request.headers.get("host", "")) in self.allowed_hosts

    def origin_ok(self, request: Request) -> bool:
        origin = request.headers.get("origin")
        if origin is None:                 # not a browser fetch (curl, scripts); the CSRF token still applies
            return True
        if origin == "null":
            return False
        parts = urlsplit(origin)
        return parts.scheme in ("http", "https") and (parts.hostname or "") in self.allowed_hosts

    def bearer_ok(self, request: Request) -> bool:
        return bool(self.api_key) and hmac.compare_digest(
            request.headers.get("authorization", ""), f"Bearer {self.api_key}")

    def authenticated(self, request: Request) -> bool:
        if not self.api_key:
            return True
        if self.bearer_ok(request):
            return True
        cookie = request.cookies.get(SESSION_COOKIE, "")
        return bool(cookie) and hmac.compare_digest(cookie, self.session_value)

    @staticmethod
    def csrf_ok(request: Request) -> bool:
        cookie = request.cookies.get(CSRF_COOKIE, "")
        header = request.headers.get(CSRF_HEADER, "")
        return bool(cookie) and hmac.compare_digest(cookie, header)

    def check(self, request: Request) -> JSONResponse | None:
        """None if the request may go on, else the refusal."""
        path = request.url.path
        if not self.host_ok(request):
            return _deny(403, "host not allowed: the dashboard only answers on localhost or the configured host")
        unsafe = request.method in UNSAFE_METHODS
        if unsafe and not self.origin_ok(request):
            return _deny(403, "cross-origin request refused")
        if path == "/admin/api/login" or path == "/admin/api/csrf":
            return None                    # login checks the key itself; csrf only sets a cookie
        if not self.authenticated(request):
            if path.startswith("/ui") and not unsafe:
                return None                # pages show a login form; they hold no data of their own
            return _deny(401, "missing or invalid API key")
        if unsafe and not self.bearer_ok(request) and not self.csrf_ok(request):
            return _deny(403, f"missing or invalid CSRF token: send the {CSRF_COOKIE} cookie value in {CSRF_HEADER}")
        return None


def _deny(status: int, detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status, headers=SECURITY_HEADERS)


def _csrf_token(request: Request) -> str:
    return request.cookies.get(CSRF_COOKIE) or secrets.token_urlsafe(32)


def _set_csrf(response, token: str) -> None:
    # Readable by the page's own script (double submit); SameSite=Strict keeps it off cross-site requests.
    response.set_cookie(CSRF_COOKIE, token, httponly=False, samesite="strict", path="/")


def install(app: FastAPI, cfg: Config, api_key: str | None) -> None:
    """Mount the guard, /admin/api and /ui on the gateway app (no-op routes when the dashboard is off)."""
    enabled, reason = dashboard_enabled(cfg, api_key)
    app.state.dashboard = {"enabled": enabled, "reason": reason}
    log.info("dashboard: %s", reason if not enabled else f"on at /ui ({'API key required' if api_key else 'no API key'})")

    @app.middleware("http")
    async def admin_guard(request: Request, call_next):
        p = request.url.path
        if not (p == "/ui" or p.startswith("/ui/") or p.startswith("/admin/")):
            return await call_next(request)
        if not enabled:
            return _deny(404, f"dashboard is {reason}")
        refused = guard.check(request)
        if refused is not None:
            request.state.error = refused.body.decode()[:200]
            return refused
        resp = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            resp.headers.setdefault(k, v)
        return resp

    if not enabled:
        return
    guard = Guard(cfg, api_key)
    app.state.check_lock = asyncio.Lock()
    api = APIRouter(prefix="/admin/api")

    @api.get("/csrf")
    async def csrf(request: Request):
        token = _csrf_token(request)
        resp = JSONResponse({"csrf_token": token, "header": CSRF_HEADER})
        _set_csrf(resp, token)
        return resp

    @api.post("/login")
    async def login(request: Request):
        if not guard.api_key:
            return JSONResponse({"ok": True, "auth": "none"})
        key = await _login_key(request)
        if not isinstance(key, str) or not hmac.compare_digest(key, guard.api_key):
            log.warning("dashboard: failed login from %s", request.client.host if request.client else "?")
            if request.headers.get("hx-request") == "true":
                return PlainTextResponse("Wrong API key.", 401, headers=SECURITY_HEADERS)
            return _deny(401, "wrong API key")
        resp = JSONResponse({"ok": True, "auth": "key"}, headers=_htmx_redirect(request))
        resp.set_cookie(SESSION_COOKIE, guard.session_value, httponly=True, samesite="strict", path="/")
        _set_csrf(resp, _csrf_token(request))
        return resp

    @api.post("/logout")
    async def logout(request: Request):
        resp = JSONResponse({"ok": True}, headers=_htmx_redirect(request))
        resp.delete_cookie(SESSION_COOKIE, path="/")
        return resp

    from .status import StatusReader
    app.state.status = StatusReader(cfg, app.state.registry, app.state.upstreams, app.state.gate)

    @api.get("/status")
    async def status():
        """Live state: upstream health and processes, what each upstream has loaded, models, residency."""
        return await app.state.status.read()

    from fastapi import HTTPException, Query
    from fastapi.responses import StreamingResponse
    from . import logview

    @api.post("/models/{name}/{action}")
    async def model_action(name: str, action: str):
        """load: warm the model as a request would (one-large-model rule applies). unload: free its memory."""
        status, body = await control(app, "model", name, action)
        return JSONResponse(body, status)

    @api.post("/upstreams/{key}/{action}")
    async def upstream_action(key: str, action: str):
        """start or stop an upstream that has a launch block. Stop waits for running requests to finish."""
        status, body = await control(app, "upstream", key, action)
        return JSONResponse(body, status)

    @api.post("/reload")
    async def reload_config():
        """Load models.yaml again and apply it without a restart (SPEC 3.5). A bad file changes nothing: 422."""
        from .reload import ReloadError, reload
        try:
            return await reload(app)
        except ReloadError as e:
            return JSONResponse({"detail": e.detail}, e.status)

    @api.get("/config")
    async def config_read():
        """models.yaml as written (`raw`) and parsed, with secret-looking values redacted (SPEC 3.9)."""
        from . import configedit
        try:
            return await asyncio.to_thread(configedit.read, app)
        except configedit.EditError as e:
            return JSONResponse({"detail": e.detail}, e.status)

    @api.post("/config/models")
    async def config_add_model(request: Request):
        """{"name", "backend", "upstream"?, "upstream_model"?, "large"?, "license"?, "description"?, "base"?}: add
        one model to models.yaml (comments kept), validate, keep the old file as .bak, write it, reload (SPEC 3.9).
        Only these fields: launch commands, runtimes and upstreams still come only from the file itself."""
        from . import configedit
        data = await _json_or_form(request)
        if not isinstance(data, dict):
            return JSONResponse({"detail": "send a JSON object"}, 422)
        try:
            return await configedit.add(app, data)
        except configedit.EditError as e:
            return JSONResponse({"detail": e.detail}, e.status)

    @api.post("/check")
    async def check_all():
        """The canned request of `systemone-gateway check`, to every model in turn. 409 while a check runs."""
        status, body = await run_check(app, None, guard.api_key)
        return JSONResponse(body, status)

    @api.post("/check/{name:path}")         # model names may contain "/"
    async def check_model(name: str):
        """The same canned request to one model. 404 unknown model; 409 while a check runs."""
        status, body = await run_check(app, [name], guard.api_key)
        return JSONResponse(body, status)

    @api.get("/inventory")
    async def inventory_list():
        """Model weights in the HF cache and LM Studio's folder, which configured models use them, which are missing."""
        from . import inventory
        return await asyncio.to_thread(inventory.scan, app.state.cfg)

    @api.post("/inventory/delete")
    async def inventory_delete(request: Request):
        """{"root": "hf" | "lmstudio", "repo": "org/name", "confirm": true}. Without confirm: a dry run."""
        status, body = await delete_weights(await _json_or_form(request))
        return JSONResponse(body, status)

    @api.get("/hf/search")
    async def hf_search(q: str = "", format: str = "", decision: bool = False, limit: int = Query(30, ge=1, le=100)):
        """Search the Hugging Face Hub (SPEC 3.7). The Hub is called from the gateway; HF_TOKEN never leaves it."""
        from . import hub
        try:
            return {"results": await asyncio.to_thread(hub.search, q, format, decision, limit),
                    "token": bool(hub.token())}
        except hub.HubError as e:
            return JSONResponse({"detail": e.detail}, e.status)

    @api.get("/hf/models/{repo:path}")
    async def hf_model(repo: str, card: bool = True):
        """One Hub repo: license, files and sizes, weight sets with a memory fit estimate, sanitized card HTML."""
        from . import hub
        try:
            return await asyncio.to_thread(hub.model, repo, card)
        except hub.HubError as e:
            return JSONResponse({"detail": e.detail}, e.status)

    from .downloads import DownloadError, Downloads
    app.state.downloads = Downloads(app)

    @api.get("/downloads")
    async def downloads_list():
        """Download jobs, newest first (SPEC 3.8). In memory: they survive a page reload, not a restart."""
        return {"downloads": app.state.downloads.rows()}

    @api.post("/downloads")
    async def downloads_start(request: Request):
        """{"repo", "files": [...], "via": "hf" | "router", "upstream"?, "confirm": true}. Without confirm: the
        plan (sizes, free space) and nothing starts. 507 when free space is short."""
        status, body = await start_download(app, await _json_or_form(request))
        return JSONResponse(body, status)

    @api.post("/downloads/{job_id}/{action}")
    async def downloads_action(job_id: str, action: str):
        """cancel, pause (router downloads only) or resume a download."""
        try:
            return (await app.state.downloads.action(job_id, action)).public()
        except DownloadError as e:
            return JSONResponse({"detail": e.detail}, e.status)

    @api.get("/requests")
    async def requests(model: str | None = None, limit: int = Query(100, ge=1, le=500)):
        """Recent /v1/systemone requests (newest first, in memory) and a per-model latency and error summary."""
        r = app.state.recent
        return {"size": r.size, "keeps_bodies": r.keep_bodies, "summary": r.summary(),
                "requests": r.list(model, limit)}

    @api.get("/logs")
    async def logs_list():
        """Log files in server.log_dir (current and rotated). Nothing else on disk is reachable."""
        d = cfg.server.log_dir
        return {"enabled": bool(d), "log_dir": d, "files": await asyncio.to_thread(logview.list_logs, d)}

    @api.get("/logs/{name}")
    async def logs_tail(name: str, tail: int = Query(200, ge=0, le=logview.MAX_TAIL),
                        level: str | None = None, model: str | None = None, status: str | None = None,
                        q: str | None = None):
        """The last `tail` lines of a listed log (continuing into rotated copies), then filtered."""
        if not logview.valid_level(level):
            raise HTTPException(422, f"level must be one of {', '.join(logview.LEVELS)}")
        try:                                        # file reads run in a worker thread, off the event loop
            raw = await asyncio.to_thread(logview.tail, cfg.server.log_dir, name, tail)
        except logview.LogNotFound:
            raise HTTPException(404, f"no log named {name!r} in the log directory")
        lines = [logview.parse(t) for t in raw]
        keep = [vars(x) for x in lines if logview.matches(x, level, model, status, q)]
        return {"name": name, "lines": keep}

    @api.get("/logs/{name}/stream")
    async def logs_stream(name: str):
        """Server-sent events: one `data:` message (a JSON string) per line appended after connecting."""
        try:
            gen = logview.follow(cfg.server.log_dir, name)
            first = await gen.__anext__()           # resolves the name now, so an unknown one is a 404
        except logview.LogNotFound:
            raise HTTPException(404, f"no log named {name!r} in the log directory")

        async def events():
            yield first
            async for e in gen:
                yield e
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"cache-control": "no-store", "x-accel-buffering": "no"})

    @api.get("/info")
    async def info():
        """Gateway settings as the dashboard needs them. Secrets are never included."""
        return gateway_info(cfg, guard)

    app.include_router(api)

    from . import dashboard
    dashboard.mount(app, cfg, guard)


def gateway_info(cfg: Config, guard: "Guard") -> dict:
    """What /admin/api/info returns and the Overview page shows. Never includes a secret."""
    def upstream(key, u):
        d = {"base_url": u.base_url, "launch": u.launch is not None, "health_path": u.health_path,
             "unload_path": u.unload_path}
        if u.token_env:
            d["token_env"] = u.token_env
            d["token_set"] = u.token() is not None
        return d
    return {
        "version": _version(),
        "auth": "key" if guard.api_key else "none",
        "server": {"host": cfg.server.host, "port": cfg.server.port, "log_dir": cfg.server.log_dir,
                   "default_model": cfg.server.default_model},
        "upstreams": _all_upstreams(cfg, upstream),
    }


async def _login_key(request: Request) -> str:
    """The key from a JSON body ({"key": ...}) or a form post (key=...), as the login form sends it."""
    body = await request.body()
    try:
        if request.headers.get("content-type", "").startswith("application/json"):
            key = json.loads(body).get("key", "")
        else:                              # urlencoded; parsed here so python-multipart is not needed
            key = (parse_qs(body.decode(), max_num_fields=5).get("key") or [""])[0]
    except (ValueError, AttributeError, UnicodeDecodeError):
        return ""
    return key if isinstance(key, str) else ""


async def _json_or_form(request: Request) -> dict:
    """A small JSON object body, or a urlencoded form as htmx sends it (python-multipart is not needed)."""
    body = await request.body()
    try:
        if request.headers.get("content-type", "").startswith("application/json"):
            data = json.loads(body or b"{}")
            return data if isinstance(data, dict) else {}
        return {k: v[0] for k, v in parse_qs(body.decode(), max_num_fields=10).items()}
    except (ValueError, UnicodeDecodeError):
        return {}


async def delete_weights(data: dict) -> tuple[int, dict]:
    """Delete one repo found by the inventory scan (issue #18). Input picks an entry of the scan; the path deleted
    always comes from the scan, never from the request."""
    from . import inventory
    root, repo = data.get("root"), data.get("repo")
    confirm = data.get("confirm") in (True, "true", "1", "yes")
    if not isinstance(root, str) or not isinstance(repo, str):
        return 422, {"detail": "send root and repo"}
    try:
        result = await asyncio.to_thread(inventory.delete, root, repo, confirm)
    except inventory.DeleteRefused as e:
        log.warning("admin: delete %s from %s refused: %s", repo, root, e.detail)
        return e.status, {"detail": e.detail}
    if result["deleted"]:
        log.info("admin: deleted %s from %s (%s, %d bytes)", repo, root, result["path"], result["size"])
    return 200, result


async def start_download(app: FastAPI, data: dict) -> tuple[int, dict]:
    """Plan a download, or start it when `confirm` is set. Returns (HTTP status, JSON body)."""
    from .downloads import DownloadError
    confirm = data.get("confirm") in (True, "true", "1", "yes")
    try:
        if not confirm:
            plan = await app.state.downloads.plan(data)
            plan.pop("sizes", None)
            return 200, {"plan": plan, "started": False}
        job = await app.state.downloads.start(data)
    except DownloadError as e:
        log.warning("admin: download %s refused: %s", data.get("repo"), e.detail)
        return e.status, {"detail": e.detail}
    return 200, {"started": True, "download": job.public()}


def _htmx_redirect(request: Request) -> dict:
    """htmx follows HX-Redirect after login and logout; other clients ignore it."""
    return {"hx-redirect": "/ui"} if request.headers.get("hx-request") == "true" else {}


def _all_upstreams(cfg: Config, describe) -> dict:
    """Top-level upstreams plus those given inline on a model (`base_url`), under the keys the backends use."""
    out = {k: describe(k, u) for k, u in cfg.upstreams.items()}
    for name in cfg.models:
        found = cfg.upstream_for(name)
        if found and found[0] not in out:
            out[found[0]] = describe(*found)
    return out


def _version() -> str:
    from . import __version__
    return __version__


ACTIONS = {"model": ("load", "unload"), "upstream": ("start", "stop")}


async def control(app: FastAPI, what: str, target: str, action: str) -> tuple[int, dict]:
    """Run one dashboard action (issue #15) and log it. Returns (HTTP status, JSON body)."""
    from .backends import BackendUnavailable
    from .residency import ControlError
    gate = app.state.gate
    known = app.state.registry if what == "model" else app.state.upstreams
    if action not in ACTIONS[what]:
        log.warning("admin: %s %s %s: unknown action", action, what, target)
        return 404, {"detail": f"unknown action {action!r}; use one of {', '.join(ACTIONS[what])}"}
    if target not in known:
        log.warning("admin: %s %s %s: unknown %s", action, what, target, what)
        return 404, {"detail": f"unknown {what} {target!r}"}
    fn = getattr(gate, action if what == "model" else f"{action}_upstream")
    try:
        result = await fn(target)
    except ControlError as e:
        status, body = e.status, {"detail": e.detail}
    except BackendUnavailable as e:
        status, body = 503, {"detail": f"{what} {target!r} unavailable: {e}"}
    else:
        status, body = 200, result
    app.state.status.invalidate()
    log.log(logging.INFO if status == 200 else logging.WARNING, "admin: %s %s %s: %s", action, what, target,
            body.get("how") or body.get("detail"))
    return status, body


async def run_check(app: FastAPI, names: list[str] | None, api_key: str | None) -> tuple[int, dict]:
    """Run `systemone-gateway check` in-process (issue #23): the canned request goes through the gateway's own
    /v1/systemone route, so it is logged, counted in recent requests and answered exactly as for any client.

    Models are checked one at a time, and only one check runs at once, so a launch-on-first-request upstream
    loads one model at a time. Returns (HTTP status, {"results": [...], "counts": {...}}).
    """
    import httpx
    from . import check
    registry = app.state.registry
    unknown = [n for n in names or [] if n not in registry]
    if unknown:
        return 404, {"detail": f"unknown model {unknown[0]!r}"}
    lock: asyncio.Lock = app.state.check_lock
    if lock.locked():
        return 409, {"detail": "a check is already running; wait for it to finish"}
    async with lock:
        todo = list(names or registry)
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        headers["user-agent"] = "systemone-gateway dashboard check"
        # No client timeout beyond the CLI's: the backend's own launch and request timeouts bound each request.
        # raise_app_exceptions=False: a backend that raises gives its model a 500 row, as over a socket, instead of
        # losing the whole run.
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                     base_url="http://127.0.0.1",
                                     headers=headers, timeout=check.TIMEOUT) as client:
            results = []
            for name in todo:
                b = registry.get(name)              # a reload may have removed it since the list was taken
                expect = getattr(b, "kind", None) != "mock"     # mock answers are arbitrary
                results.append(await check.check_one_async(client, name, expect=expect))
    for r in results:
        log.log(logging.INFO if r["result"] == "ok" else logging.WARNING, "admin: check model %s: %s (%ss)",
                r["model"], r["result"], r["seconds"])
    app.state.status.invalidate()
    return 200, {"results": results, "counts": check.counts(results)}
