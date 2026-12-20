"""Dashboard pages at /ui: server-rendered Jinja2 templates with htmx, assets shipped in this package (SPEC 3.4).

Everything is served by the gateway itself; pages load nothing from other hosts. The guard in admin.py runs before
every route here. Pages carry the CSRF token in `hx-headers`, so htmx requests pass the guard without page script.
"""
import asyncio
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .. import logview
from ..admin import control
from ..config import Config

HERE = Path(__file__).parent
STATIC = HERE / "static"
# Plain words for the `how` of a finished action.
HOW = {"loaded": "loaded", "loading": "loading; the Overview shows when it is loaded", "started": "running; the model loads on its first request",
       "unloaded": "unloaded", "stopped": "stopped", "stopped upstream": "its upstream was stopped",
       "already stopped": "already stopped"}

templates = Jinja2Templates(directory=HERE / "templates")

# (path, title, template). The order is the navigation order.
PAGES = [
    ("/ui", "Overview", "overview.html"),
    ("/ui/models", "Models", "models.html"),
    ("/ui/logs", "Logs", "logs.html"),
    ("/ui/disk", "On disk", "inventory.html"),
    ("/ui/hf", "Hugging Face", "hf.html"),
    ("/ui/downloads", "Downloads", "downloads.html"),
    ("/ui/config", "Config", "config.html"),
]


def mount(app: FastAPI, cfg: Config, guard) -> None:
    from ..admin import _csrf_token, _set_csrf, gateway_info

    app.mount("/ui/static", StaticFiles(directory=STATIC), name="ui-static")

    def render(request: Request, template: str, title: str, **ctx) -> HTMLResponse:
        token = _csrf_token(request)
        authed = guard.authenticated(request)
        resp = templates.TemplateResponse(request, template if authed else "login.html", {
            "title": title if authed else "Sign in", "pages": PAGES, "path": request.url.path,
            "csrf_token": token, "auth": "key" if guard.api_key else "none", "authed": authed, **ctx})
        _set_csrf(resp, token)
        return resp

    def page(path: str, title: str, template: str):
        async def handler(request: Request):
            extra = {}
            if guard.authenticated(request):
                extra = {"info": gateway_info(cfg, guard), "models": cfg.models}
                if template == "logs.html":
                    extra.update(_logs_context(request))
                if template == "config.html":
                    extra.update(await _config_context(request))
                if template == "hf.html":
                    from .. import hub
                    extra.update(known=hub.known_repos(app.state.cfg), hf_token=bool(hub.token()),
                                 formats=hub.FORMATS)
            return render(request, template, title, **extra)
        handler.__name__ = "ui_" + (path.rsplit("/", 1)[-1] or "overview")
        app.add_api_route(path, handler, methods=["GET"], response_class=HTMLResponse, include_in_schema=False)

    for path, title, template in PAGES:
        page(path, title, template)

    async def _config_context(request: Request) -> dict:
        from .. import configedit
        try:
            view, error = await asyncio.to_thread(configedit.read, app), None
        except configedit.EditError as e:
            view, error = None, e.detail
        q = request.query_params
        files = [f for f in q.getlist("file") if f]
        return {"view": view, "view_error": error, "running": app.state.cfg,
                "suggest": configedit.suggest(app.state.cfg, q.get("repo", ""), files, q.get("via", ""),
                                          q.get("upstream", "")),
                "backends": sorted(_backend_kinds())}

    def _logs_context(request: Request) -> dict:
        files = logview.list_logs(cfg.server.log_dir)
        names = [f["name"] for f in files]
        q = request.query_params
        name = q.get("name") if q.get("name") in names else ("gateway.log" if "gateway.log" in names
                                                              else (names[0] if names else None))
        return {"log_dir": cfg.server.log_dir, "files": files, "selected": name, "levels": logview.LEVELS,
                "f": {"tail": q.get("tail", "200"), "level": q.get("level", ""), "model": q.get("model", ""),
                      "status": q.get("status", ""), "q": q.get("q", ""), "follow": q.get("follow") == "on"}}

    @app.get("/ui/partials/logs", response_class=HTMLResponse, include_in_schema=False)
    async def ui_logs(request: Request, name: str = "", tail: int = 200, level: str = "", model: str = "",
                      status: str = "", q: str = "", follow: str = ""):
        """The log lines, re-rendered with their own polling trigger: every 2 s while Follow is ticked."""
        if not guard.authenticated(request):
            return HTMLResponse("Sign in again to read logs.", 401)
        if not logview.valid_level(level):
            return PlainTextResponse("Unknown level.", 422)
        try:                                        # file reads run in a worker thread, off the event loop
            raw = await asyncio.to_thread(logview.tail, cfg.server.log_dir, name, max(0, min(tail, logview.MAX_TAIL)))
        except logview.LogNotFound:
            return PlainTextResponse("No such log file.", 404)    # never echo the request's name as HTML
        lines = [x for x in map(logview.parse, raw)
                 if logview.matches(x, level or None, model or None, status or None, q or None)]
        return templates.TemplateResponse(request, "log_lines.html", {
            "lines": lines, "follow": follow == "on", "total": len(raw), "name": name})

    # Registered before the generic /ui/actions/{what}/{target}/{action} route, which would match these paths too.
    @app.post("/ui/actions/downloads", response_class=HTMLResponse, include_in_schema=False)
    async def ui_download_start(request: Request):
        """Download buttons on the Hugging Face page; the browser asks first (hx-confirm)."""
        from ..admin import _json_or_form, start_download
        data = await _json_or_form(request)
        status, body = await start_download(app, {**data, "confirm": True})
        ok = status == 200
        text = (f"download {body['download']['id']} {body['download']['state']}; see the Downloads page"
                if ok else body.get("detail", "failed"))
        resp = templates.TemplateResponse(request, "action_result.html", {
            "ok": ok, "verb": "Download", "target": str(data.get("repo", "")), "text": text})
        resp.headers["HX-Trigger"] = "downloads-changed"
        return resp

    @app.post("/ui/actions/downloads/{job_id}/{action}", response_class=HTMLResponse, include_in_schema=False)
    async def ui_download_action(request: Request, job_id: str, action: str):
        from ..downloads import DownloadError
        try:
            job = await app.state.downloads.action(job_id, action)
            ok, text = True, job.state
        except DownloadError as e:
            ok, text = False, e.detail
        resp = templates.TemplateResponse(request, "action_result.html", {
            "ok": ok, "verb": action.capitalize(), "target": f"download {job_id}", "text": text})
        resp.headers["HX-Trigger"] = "downloads-changed"
        return resp

    @app.get("/ui/partials/downloads", response_class=HTMLResponse, include_in_schema=False)
    async def ui_downloads(request: Request):
        if not guard.authenticated(request):
            return HTMLResponse("Sign in again to see downloads.", 401)
        return templates.TemplateResponse(request, "download_rows.html", {
            "jobs": app.state.downloads.rows(), "actions": _download_actions})

    @app.post("/ui/actions/check", response_class=HTMLResponse, include_in_schema=False)
    @app.post("/ui/actions/check/{name:path}", response_class=HTMLResponse, include_in_schema=False)
    async def ui_check(request: Request, name: str | None = None):
        """Check buttons on the Models page (issue #23): the canned request of `systemone-gateway check`.
        Registered before the generic action route, so a model name with "/" reaches it."""
        from ..admin import run_check
        status, body = await run_check(app, [name] if name is not None else None, guard.api_key)
        if status != 200:
            return templates.TemplateResponse(request, "action_result.html", {
                "ok": False, "verb": "Check", "target": name or "all models", "text": body["detail"]})
        resp = templates.TemplateResponse(request, "check_results.html", body)
        resp.headers["HX-Trigger"] = "status-changed"
        return resp

    @app.post("/ui/actions/config/models", response_class=HTMLResponse, include_in_schema=False)
    async def ui_config_add(request: Request):
        """The Config page's Add model form (SPEC 3.9). The guard has already checked the POST."""
        from .. import configedit
        from ..admin import _json_or_form
        data = await _json_or_form(request)
        name, r = data.get("name", ""), None
        try:
            r = await configedit.add(app, data)
        except configedit.EditError as e:
            ok, text = False, e.detail
        else:
            ok = "reload_error" not in r
            kept = f" (previous file kept as {Path(r['backup']).name})" if r.get("backup") else ""
            text = f"saved to {r['path']}{kept}; " + (
                f"reload failed: {r['reload_error']}" if not ok else
                _reload_text(r["reload"]) if "reload" in r else "not reloaded")
            if r.get("preset"):
                text += ". " + r["preset"]
        resp = templates.TemplateResponse(request, "action_result.html", {
            "ok": ok, "verb": "Add model", "target": name, "text": text,
            "base": r["sha"] if r else None})          # the file changed: later additions name its new sha
        resp.headers["HX-Trigger"] = "status-changed"
        return resp

    @app.post("/ui/actions/{what}/{target}/{action}", response_class=HTMLResponse, include_in_schema=False)
    async def ui_action(request: Request, what: str, target: str, action: str):
        """Dashboard buttons. The guard has already checked Host, Origin, session and CSRF token (POST)."""
        kinds = {"models": "model", "upstreams": "upstream"}
        if what not in kinds:
            return PlainTextResponse("Unknown action.", 404)
        status, body = await control(app, kinds[what], target, action)
        ok = status == 200
        text = HOW.get(body.get("how"), body.get("how")) if ok else body.get("detail", "failed")
        resp = templates.TemplateResponse(request, "action_result.html", {
            "ok": ok, "verb": action.capitalize(), "target": target, "text": text})
        resp.headers["HX-Trigger"] = "status-changed"   # Overview refreshes its live tables at once
        return resp

    @app.get("/ui/partials/inventory", response_class=HTMLResponse, include_in_schema=False)
    async def ui_inventory(request: Request):
        """The On disk page's tables, loaded after the page (a cache scan can take a moment)."""
        if not guard.authenticated(request):
            return HTMLResponse("Sign in again to see what is on disk.", 401)
        from .. import inventory
        inv = await asyncio.to_thread(inventory.scan, app.state.cfg)
        return templates.TemplateResponse(request, "inventory_tables.html", {"inv": inv})

    @app.post("/ui/actions/inventory/delete", response_class=HTMLResponse, include_in_schema=False)
    async def ui_inventory_delete(request: Request):
        """Delete buttons on the On disk page; the browser asks for confirmation first (hx-confirm)."""
        from ..admin import _json_or_form, delete_weights
        data = await _json_or_form(request)
        status, body = await delete_weights({**data, "confirm": True})
        ok = status == 200
        text = f"deleted, {_size(body['size'])} freed" if ok else body.get("detail", "failed")
        resp = templates.TemplateResponse(request, "action_result.html", {
            "ok": ok, "verb": "Delete", "target": str(data.get("repo", "")), "text": text})
        resp.headers["HX-Trigger"] = "inventory-changed"
        return resp

    @app.get("/ui/partials/hf/search", response_class=HTMLResponse, include_in_schema=False)
    async def ui_hf_search(request: Request, q: str = "", format: str = "", decision: str = ""):
        """Hub search results for the Hugging Face page."""
        if not guard.authenticated(request):
            return HTMLResponse("Sign in again to search the Hub.", 401)
        from .. import hub
        try:
            rows, error = await asyncio.to_thread(hub.search, q, format, decision == "on"), None
        except hub.HubError as e:
            rows, error = [], e.detail
        return templates.TemplateResponse(request, "hf_results.html", {"rows": rows, "error": error})

    @app.get("/ui/partials/hf/model", response_class=HTMLResponse, include_in_schema=False)
    async def ui_hf_model(request: Request, repo: str = ""):
        """One repo's card, files and fit estimate. The card HTML comes from hub.render_card (raw HTML escaped)."""
        if not guard.authenticated(request):
            return HTMLResponse("Sign in again to see the model.", 401)
        from .. import hub
        try:
            m, error = await asyncio.to_thread(hub.model, repo), None
        except hub.HubError as e:
            m, error = None, e.detail
        from ..downloads import free_bytes, routers_of
        from ..inventory import hf_root
        routers = routers_of(app)
        try:
            free = await asyncio.to_thread(free_bytes, hf_root())
        except OSError:
            free = None
        return templates.TemplateResponse(request, "hf_model.html", {"m": m, "error": error, "repo": repo,
                                                                     "routers": routers, "free": free})

    @app.post("/ui/actions/reload", response_class=HTMLResponse, include_in_schema=False)
    async def ui_reload(request: Request):
        """The Config page's Reload button (SPEC 3.5). The guard has already checked the POST."""
        from ..reload import ReloadError, reload
        try:
            r = await reload(app)
        except ReloadError as e:
            ok, text = False, e.detail
        else:
            ok, text = True, _reload_text(r)
        resp = templates.TemplateResponse(request, "action_result.html", {
            "ok": ok, "verb": "Reload", "target": "models.yaml", "text": text})
        resp.headers["HX-Trigger"] = "status-changed"
        return resp

    @app.get("/ui/partials/requests", response_class=HTMLResponse, include_in_schema=False)
    async def ui_requests(request: Request):
        """The Overview's recent requests and per-model latency, polled by htmx."""
        if not guard.authenticated(request):
            return HTMLResponse("Sign in again to see recent requests.", 401)
        r = app.state.recent
        return templates.TemplateResponse(request, "requests.html", {
            "summary": r.summary(), "rows": r.list(limit=20), "size": r.size, "total": len(r), "now": time.time()})

    @app.get("/ui/partials/status", response_class=HTMLResponse, include_in_schema=False)
    async def ui_status(request: Request):
        """The live part of the Overview, polled by htmx. No session (key set): 401, nothing rendered."""
        if not guard.authenticated(request):
            return HTMLResponse("Sign in again to see live state.", 401)
        return templates.TemplateResponse(request, "status.html", {"s": await app.state.status.read(),
                                                                   "now": time.time()})


def _download_actions(job: dict) -> list[str]:
    """The buttons a download row offers in its state."""
    if job["state"] in ("queued", "running"):
        return ["pause", "cancel"] if job["via"] == "router" else ["cancel"]
    if job["state"] == "paused":
        return ["resume", "cancel"]
    if job["state"] in ("failed", "cancelled"):
        return ["resume"]
    return []


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


templates.env.filters["size"] = _size


def _backend_kinds():
    from ..backends import KINDS
    return KINDS


def _reload_text(r: dict) -> str:
    m, u = r["models"], r["upstreams"]
    parts = [f"{label} {', '.join(m[k])}" for k, label in
             (("added", "added"), ("removed", "removed"), ("changed", "changed")) if m[k]]
    if u["stopped"]:
        parts.append(f"stopped upstream {', '.join(u['stopped'])}")
    if r["restart_needed"]:
        parts.append(f"restart to apply server.{', server.'.join(r['restart_needed'])}")
    return "; ".join(parts) or "no changes"
