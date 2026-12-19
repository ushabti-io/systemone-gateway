"""The gateway: one FastAPI app that routes /v1/systemone to a backend by `model`."""
import asyncio
import hmac
import os
import signal
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import admin, backends, logs, reload
from .config import Config
from .logs import log
from .recent import RecentRequests
from .residency import LargeModelGate
from .schema import BadBackendResponse, SystemOneRequest, check_response


# Successful GETs under these paths are logged at DEBUG: the Logs page's Follow polls every 2 s.
QUIET_PREFIXES = ("/ui/static/", "/ui/partials/")


def create_app(cfg: Config, api_key: str | None = None, config_path: str | None = None) -> FastAPI:
    """config_path: the file `cfg` came from, for reloads (POST /admin/api/reload, SIGHUP). None: no reload."""
    api_key = api_key if api_key is not None else os.environ.get("SYSTEMONE_GATEWAY_API_KEY") or None
    registry, upstreams = backends.build_all(cfg)
    gate = LargeModelGate(registry, upstreams)

    logs.setup(cfg.server.log_dir)

    @asynccontextmanager
    async def lifespan(app):
        logs.attach_uvicorn()
        log.info("gateway: %d models, %d upstreams%s", len(registry), len(upstreams),
                 f", logs in {cfg.server.log_dir}" if cfg.server.log_dir else "")
        # The SIGHUP handler goes in first, so a SIGHUP during a slow eager start reloads instead of ending the
        # process; the reload waits for the lock that the eager start holds.
        sighup = _on_sighup(app)
        async with app.state.reload_lock:
            for name, b in list(registry.items()):
                if cfg.models[name].start == "eager":
                    try:
                        async with gate.use(name):
                            await b.start()
                    except backends.BackendUnavailable:
                        pass                # reported by /v1/models; retried on the next request
        yield
        if sighup:
            asyncio.get_running_loop().remove_signal_handler(signal.SIGHUP)
            await asyncio.gather(*app.state.sighup_tasks, return_exceptions=True)
        async with app.state.reload_lock:   # waits for a reload still running; later ones are refused
            app.state.shutting_down = True
        await asyncio.gather(*app.state.retiring, return_exceptions=True)   # upstreams a reload is still stopping
        if getattr(app.state, "downloads", None) is not None:
            await app.state.downloads.close()   # fetch processes and router polls (downloads.py)
        for b in list(registry.values()):
            await b.stop()
        for u in list(upstreams.values()):
            await u.close()

    app = FastAPI(title="systemone-gateway", lifespan=lifespan)
    app.state.registry, app.state.upstreams, app.state.gate = registry, upstreams, gate
    # A reload (reload.py) swaps the contents of cfg.models, registry and upstreams in place, so every route
    # below and in admin.py sees the new config through the same objects.
    app.state.cfg, app.state.config_path, app.state.reload_lock = cfg, config_path, asyncio.Lock()
    app.state.retiring = set()             # retirement tasks of reloads (reload.py), awaited on shutdown
    app.state.retire_barriers = []         # (base_url, event set once that retired upstream is stopped)
    app.state.recent = recent = RecentRequests(keep_bodies=cfg.server.keep_request_bodies)
    admin.install(app, cfg, api_key)       # registered first, so the request logger below wraps it

    @app.middleware("http")
    async def auth_and_ids(request: Request, call_next):
        started = time.perf_counter()
        if api_key and request.url.path.startswith("/v1") and not hmac.compare_digest(
                request.headers.get("authorization", ""), f"Bearer {api_key}"):
            resp = JSONResponse({"detail": "missing or invalid API key"}, 401, {"www-authenticate": "Bearer"})
        else:
            resp = await call_next(request)
        rid = request.headers.get("x-typesafe-request-id") or uuid.uuid4().hex
        ms = (time.perf_counter() - started) * 1000
        resp.headers["x-typesafe-request-id"] = rid
        resp.headers["server-timing"] = f"gateway;dur={ms:.1f}"
        if request.url.path != "/healthz":
            model = getattr(request.state, "model", None)
            error = getattr(request.state, "error", None)
            line = (f"{request.method} {request.url.path} {resp.status_code} {ms:.0f}ms"
                    + (f" model={model}" if model else "") + f" id={rid[:12]}" + (f" error={error}" if error else ""))
            if request.url.path == "/v1/systemone" and request.method == "POST":
                recent.record(model, resp.status_code, ms, rid, error, getattr(request.state, "body", None))
            if resp.status_code >= 400:
                log.warning(line)
            elif request.method == "GET" and request.url.path.startswith(QUIET_PREFIXES):
                log.debug(line)             # dashboard polling and assets would bury requests in the log
            else:
                log.info(line)
        return resp

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/v1/models")
    async def models():
        out = {"models": [b.info() for b in registry.values()], "default_model": cfg.server.default_model}
        if any(m.large for m in cfg.models.values()):
            out["large_model"] = gate.info()
        return out

    def fail(request: Request, status: int, detail):
        request.state.error = str(detail)[:500]
        return HTTPException(status, detail)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        errs = exc.errors()
        request.state.error = "; ".join(f"{'.'.join(map(str, e.get('loc', ())))}: {e.get('msg')}" for e in errs)[:500]
        return JSONResponse({"detail": jsonable_encoder(errs)}, 422)

    @app.post("/v1/systemone")
    async def systemone(req: SystemOneRequest, request: Request):
        name = req.model or cfg.server.default_model
        request.state.model = name
        if cfg.server.keep_request_bodies:
            request.state.body = req.model_dump(mode="json", exclude_none=True)
        if name is None:
            raise fail(request, 422, "no `model` given and no default_model configured")
        b = registry.get(name)
        if b is None:
            raise fail(request, 404, f"unknown model {name!r}; configured models: {', '.join(sorted(registry))}")
        try:
            async with gate.use(name):
                await b.start()
                body = check_response(await b.decide(req), req)
        except backends.BackendRejected as e:
            raise fail(request, e.status, e.detail) from e
        except backends.BackendUnavailable as e:
            raise fail(request, 503, f"model {name!r} unavailable: {e}") from e
        except BadBackendResponse as e:
            raise fail(request, 502, f"model {name!r} returned an invalid response: {e}") from e
        return JSONResponse(body, headers={"x-systemone-gateway-backend": b.kind})

    return app


def _on_sighup(app: FastAPI) -> bool:
    """Reload the config on SIGHUP (POSIX, main thread only). uvicorn handles only SIGINT and SIGTERM, so without
    this a SIGHUP would end the process. Returns whether the handler was installed."""
    if app.state.config_path is None or not hasattr(signal, "SIGHUP"):
        return False
    tasks = app.state.sighup_tasks = set()

    async def run():
        try:
            await reload.reload(app)        # logs its own outcome
        except reload.ReloadError:
            pass
        except Exception:                   # anything else would only reach stderr from this background task
            log.exception("config reload on SIGHUP failed")

    def handle():
        t = asyncio.ensure_future(run())
        tasks.add(t)
        t.add_done_callback(tasks.discard)
    try:
        asyncio.get_running_loop().add_signal_handler(signal.SIGHUP, handle)
    except (NotImplementedError, RuntimeError, ValueError):
        return False
    log.info("config: send SIGHUP or POST /admin/api/reload to reload %s", app.state.config_path)
    return True
