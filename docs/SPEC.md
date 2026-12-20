# systemone-gateway: API and architecture spec (v0.1)

Status: draft, 2026-12-12.

## 1. Goal

One local HTTP endpoint on an Apple Silicon Mac that any app can call to get typed,
calibrated decisions from any of several "System One" decision models, chosen per
request by name. The models today each ship their own runtime (kev's own server,
laya's pip package, clef's custom loader, MLX scripts, GGUF files); the server hides
that behind one contract.

Non-goals for v0.1: text generation, training, multi-machine scaling, a UI.

## 2. Public contract

The public API is the TypeSafe **System One** API, because two of the target
models already implement it, so their clients (for example `typesafe_sdk`) work
unchanged:

- kev-4b's card: "It implements TypeSafe's public System One API (`POST /v1/systemone`)".
- Cloudflare/clef's card: "The Clef API is fully compatible with Jev and SystemOne."

The request and response shapes below mirror `kev/api.py` in
github.com/jaredpalmer/kev, which is the open reference implementation.

### 2.1 `POST /v1/systemone`

Request:

```json
{
  "model": "kev-4b",
  "state": "I was charged twice for order 1182. Please refund one.",
  "questions": {
    "team":   {"type": "choice", "instructions": "Which team?",
               "criteria": {"billing": "Charges and refunds", "shipping": "Deliveries"}},
    "urgent": {"type": "noul", "instructions": "Reply needed today?"},
    "tone":   {"type": "score", "instructions": "How angry?",
               "criteria": ["calm", "annoyed", "furious"]}
  }
}
```

- `state`: string, object, array, number, boolean or null.
- `model`: a name from `GET /v1/models`. Optional; the configured default is used when omitted.
- `questions`: 1 or more named questions, each one of:
  - `noul`: yes/no. `criteria` optional, keys `"true"` / `"false"` with descriptions.
  - `choice`: `criteria` is an object of 1 to 255 named options with optional descriptions.
  - `score`: `criteria` is an ordered list of 1 to 255 level descriptions.

Response (200):

```json
{
  "model": "kev-4b",
  "answers": {
    "team":   {"type": "choice", "choice": "billing", "confidence": 0.91,
               "probabilities": {"billing": 0.955, "shipping": 0.045}},
    "urgent": {"type": "noul", "noul": 0.62},
    "tone":   {"type": "score", "score": 0.84, "confidence": 0.55,
               "legend": {"0": "calm", "1": "annoyed", "2": "furious"},
               "probabilities": {"0": 0.31, "1": 0.54, "2": 0.15}}
  },
  "usage": {"input_tokens": 123, "output_tokens": 9},
  "latency_ms": 41.2
}
```

Backends may add extra fields (for example laya's `abstain`, `prediction_set`,
`route`); the gateway passes them through untouched. Clients that do not know a
field must ignore it.

Response headers: `x-typesafe-request-id` (echoed if the client sent one,
generated otherwise) and `x-systemone-gateway-backend` (the backend that answered).

Errors:

| Status | When |
|---|---|
| 401 | `SYSTEMONE_GATEWAY_API_KEY` is set and the `Authorization: Bearer` header is missing or wrong |
| 404 | `model` is not a configured name |
| 422 | the request does not validate, or the backend refused it (its message is passed on) |
| 502 | the backend returned something that is not a valid response |
| 503 | the backend could not be started or did not become ready in time |

### 2.2 `GET /v1/models`

Lists every configured model, whether or not it is loaded:

```json
{"models": [{"name": "kev-4b", "backend": "systemone_http", "status": "stopped",
             "description": "...", "license": "apache-2.0"}]}
```

`status` is one of `stopped`, `starting`, `ready`, `error`.

### 2.3 `GET /healthz`

`{"ok": true}` once the gateway is up. It does not load models.

## 3. Architecture

```
app ──HTTP──▶ gateway (FastAPI, default 127.0.0.1:8700)
                 │  validate request, pick backend by `model`
                 ▼
             Backend: start() · decide(request) · stop() · info()
                 ├─ systemone_http ──▶ Upstream (shared by every model it serves; can launch and supervise it)
                 │                      ├─ Unsloth Studio :8888     kev-4b, clef, nimble, laya (safetensors)
                 │                      ├─ llama-server router :8090 native decision GGUFs (kev-9b, ...)
                 │                      ├─ KnowLine front end :8080  KnowLine-31B-Gen2, PelaAI front end on transformers
                 │                      ├─ glide-mlx server :8790    GLiDE 27B on MLX
                 │                      ├─ systemone_gateway.wrap :8791           KnowLine-12B MLX (knowline_mlx.py)
                 │                      ├─ kev.serve :8008           kev-4b on MLX
                 │                      └─ oMLX :9111                Clef and other MLX decision models; chat models
                 └─ mock                 deterministic answers, for tests and client development
```

Every runtime these models already run on speaks `POST /v1/systemone` (Unsloth Studio, llama-server, the KnowLine
front end, oMLX, LocalRouter). So the gateway does not load models itself; it is one front
door that routes by name, starts servers on demand, and normalises errors.

A model that ships inference code but no server (knowline_mlx.py has a `KnowLine` class and a one-shot CLI only)
gets one from `systemone_gateway.wrap`: a small System One server around any class with `from_pretrained(path)` and
`decide(state, questions)`. It runs as its own process, launched like any other upstream, so a large MLX model's
memory is released when the process stops and a crash does not take the gateway down. Model calls run on one worker
thread, as glide-mlx's server does, because MLX streams are per thread.

llama.cpp matters most here. Its README (tools/server, master, read 2026-12-12) says llama-server serves
`/v1/systemone` natively for GGUFs whose metadata declares a decision type (kev, laya, clef, nimble, ...), and that
its **router mode** loads and unloads several models on demand with LRU limits (`--models-max`,
`--models-memory-margin`). That already covers memory management for GGUF decision models, so the gateway leaves it
to the router instead of re-implementing it. `python -m systemone_gateway.presets` writes the router's preset file from the GGUFs
found in `~/.cache/huggingface/hub` and `~/.lmstudio/models`.

### 3.1 Configuration (`models.yaml`)

```yaml
upstreams:
  unsloth: {base_url: http://127.0.0.1:8888, token_env: UNSLOTH_TOKEN, health_path: /api/settings/systemone}
  llama:
    base_url: http://127.0.0.1:8090
    health_path: /health
    launch: {command: [llama-server, --models-preset, llama-presets.ini, --port, "8090", --models-max, "2"]}
models:
  kev-4b: {backend: systemone_http, upstream: unsloth}
  laya:   {backend: systemone_http, upstream: unsloth, upstream_model: laya-english}
  kev-9b: {backend: systemone_http, upstream: llama}
```

- `upstream_model` is the `model` value sent upstream; the response reports the public name.
- `token_env` names an environment variable; tokens never go in the file.
- A model may give `base_url` (and `launch`) inline instead of naming an upstream.
- In `launch`, a `cwd` or argument starting with `hf://org/name[@revision][/file]` becomes that path in the local
  Hugging Face cache. Nothing is downloaded: if it is missing, the request gets a 503 with the `hf download` command.
- Full example: `models.example.yaml`.

**Runtimes** (`src/systemone_gateway/runtimes.py`). An upstream can name a `runtime` instead of spelling out its
server's settings:

```yaml
upstreams:
  knowline: {runtime: knowline, model: PelaAI/KnowLine-31B-Gen2}
  glide:    {runtime: glide, model: netprojects/GLiDE-27B-MLX-8bit, options: {checkout: ~/src/glide-mlx}}
```

- A runtime is a function from `model`, `port` and `options` to the upstream settings above. It starts nothing: the
  gateway launches and supervises the result like any other upstream. Settings in the file win over the runtime's;
  `options.args` adds arguments to its command. `launch: null` keeps the runtime's other settings but never starts a
  process (for a server managed elsewhere). The launch port comes from `port`, else from `base_url` (its scheme's
  port, 80 or 443, when the URL names none), else the runtime's default. Two upstreams at one address (localhost, 127.x and ::1 count as
  one) where either launches a server are refused, so give each launched runtime its own `port`.
- `model` is a local folder when it starts with `/`, `~` or `.`, or names a folder that exists; it is passed to the
  launch as an absolute path. Anything else is a Hugging Face repo id, found in the local cache at launch.
- Built in: `unsloth`, `omlx`, `llama-router`, `knowline`, `glide`, `kev`, `wrap`. `systemone-gateway runtimes` lists
  them with their options.
- An installed package adds one with an entry point in the group `systemone_gateway.runtimes` that points at a
  `Runtime` object whose `name` matches the entry point's. It is imported only when the config names it, or by
  `systemone-gateway runtimes`. A built-in name cannot be replaced.

### 3.2 Errors from upstreams

kev.serve refuses bad input with 422 and llama-server with 400; both become 422 with the upstream's message.
A 413 (state too long for the context, oMLX) also becomes 422. llama-server's 501 (not a decision model) stays 501.
oMLX sends HTTP 200 and keepalive spaces once a request runs past about 2 s, so a failure after that (often during
a model load) arrives as 200 with an OpenAI error body `{"error": {"message", "type"}}`; the gateway reads the
`type` as the status it stands for (`invalid_request_error` 400, `not_found_error` 404, `server_error` 500) and
handles it like the same status. Source: oMLX 0.8.5 `server.py` (`_json_response_or_keepalive`,
`_with_json_keepalive`), read 2026-12-13. A connection failure marks the upstream down, returns 503, and
the next request re-checks or relaunches it. An upstream 409 (Unsloth Studio's `gpu_busy`: a chat, image or
video model is resident, so it will not serve a decision model) also returns 503, with the upstream's message and
a hint to free what it holds; the upstream is not marked down. Any other upstream status returns 503 with the
upstream's status and body.

### 3.3 Process policy

- An upstream with `launch` starts on the first request for any of its models (`start: eager` starts it at boot),
  waits for `health_path` to answer 200, and is stopped with its process group when the gateway exits.
- Memory inside one llama-server router: its own LRU limits (`--models-max`, `--models-memory-margin`). Unsloth
  manages its own. Neither can see models held by *other* processes (glide-mlx, the KnowLine front end, systemone_gateway.wrap).
- One large model at a time (v0.2, `src/systemone_gateway/residency.py`): models with `large: true` are resident one at a time.
  Before a large model answers, the gateway frees the previous large model if it was a different one:
  1. its upstream has `unload_path`: POST `{"model": <upstream model>}` there (llama-server router:
     `/models/unload?wait=1`), which frees that model and keeps the server. `{model}` in the path is replaced by
     the URL-quoted upstream model, for servers that take it in the URL (oMLX: `/v1/models/{model}/unload`);
  2. else, if the gateway launched that upstream, it stops the upstream's process group (every model on it stops);
  3. else (a server started by hand with no `unload_path`) it cannot free it, logs a warning and goes on.

  Unsloth Studio (clef): `POST /api/settings/systemone/unload` unloads its resident decision model; Studio holds
  one decision model at a time, so the route needs no model name. It is owner-only, so `UNSLOTH_TOKEN` must be the
  Studio owner's key. Studio also unloads a decision model served on llama.cpp or MLX after 300 s without a request
  (`IDLE_UNLOAD_S`); a PyTorch-served one stays until unloaded. Source: unslothai/unsloth `studio/backend`
  (`routes/settings.py`, `core/systemone/laya_runtime.py`), read 2026-12-13; not yet tried against a running Studio.

  oMLX: `POST /v1/models/{model_id}/unload` frees one model and keeps the app running (oMLX 0.8.5 `server.py`).
  The unload is asynchronous when oMLX still has work on that model: it answers 202 and frees it once that drains
  (0.4 s in a test on 2026-12-13), and a request for the same oMLX model in that window gets 409 "busy". Two
  gateway names for one oMLX model, both `large`, would hit that; different models do not.
  oMLX also has its own memory guard and idle timeout; the gateway's rule only adds that a large model on oMLX and
  one on another server are not resident together.

  Large models on the same upstream with no `unload_path` are left to that upstream; two upstream keys at one
  address (allowed only when neither launches a server) count as the same upstream. Requests already running on
  the upstream being freed finish first; switches are serialised, and small models never wait for one.
  `GET /v1/models` marks large models with `"large": true` and, when any is configured, adds
  `"large_model": {"resident": ..., "last_eviction": ...}`.

- **Dashboard actions** (3.4) use the same lock, drain and steps. Load runs the large-model rule exactly as a
  request would, starts the upstream if needed, then POSTs `{"model": <upstream model>}` to the upstream's
  `load_path` if it has one (llama-server router: `/models/load`; without one the model loads on its first
  request). Unload frees one model by steps 1 and 2 above; where neither applies (step 3) it answers 409 rather
  than warning. Stopping an upstream waits for its running requests, stops its process group and marks its models
  stopped; only upstreams the gateway launched can be stopped, and only ones with a `launch` block started.
  Starting an upstream that serves exactly one model goes through that model's load path without `load_path`: such
  a server may load its model as it starts (`systemone_gateway.wrap` does), so a large one frees the resident large
  model first, becomes resident, and its model shows `ready`. Starting an upstream for several models (a router)
  only starts the server; they load on request, where the rule applies (#41).

### 3.4 Dashboard and admin API

The gateway serves a web dashboard at `/ui` and its admin API under `/admin/api`, on the same port as `/v1/*`.
Pages are server-rendered (Jinja2 + htmx) with assets shipped in the wheel, so there is no Node build. Phases:
[ROADMAP.md](ROADMAP.md). `/v1/*` does not change.

**Threat model.** Binding to 127.0.0.1 keeps other machines out, but not the user's own browser: any web page can
send requests to `http://127.0.0.1:8700` (cross-site request forgery), and DNS rebinding can give a remote page a
hostname that resolves to 127.0.0.1, which makes its requests look same-origin. Dashboard actions download files,
edit config and stop processes, so every request to `/ui` and `/admin/api` passes a guard
(`src/systemone_gateway/admin.py`):

1. **Host allow-list.** The `Host` header must be `localhost`, `127.0.0.1`, `::1`, the bind host, or a name in
   `server.allowed_hosts`. Anything else gets 403. Rebinding attacks carry the attacker's hostname, so they stop here.
2. **Origin and CSRF token** on POST, PUT, PATCH and DELETE. An `Origin` header, when present, must name an
   allowed host. The `X-CSRF-Token` header must equal the `sog_csrf` cookie (set by `GET /ui` or
   `GET /admin/api/csrf`, `SameSite=Strict`). A cross-site page can neither read the cookie nor add a custom header
   without a CORS preflight, and the gateway sends no CORS headers.
3. **API key.** When `SYSTEMONE_GATEWAY_API_KEY` is set, admin requests need `Authorization: Bearer <key>` or the
   `HttpOnly` session cookie from `POST /admin/api/login {"key": ...}`. Bearer requests skip the CSRF check,
   because browsers never attach that header by themselves.
4. **Off by default off loopback.** `server.dashboard` unset: on when the bind host is loopback; on a non-loopback
   bind only when an API key is set. `server.dashboard: false` or `--no-dashboard` turns it off. When off, the
   routes answer 404 with the reason.
5. **No secrets out.** Responses name an upstream's `token_env` and say whether it is set, never the value.

What is trusted and what is out of scope (the operator's own account and config, a public bind without a key, a
proxy that rewrites `Host` and `Origin`) is in [SECURITY.md](../SECURITY.md#threat-model).

Every response from these routes carries `X-Frame-Options: DENY`, a CSP with `frame-ancestors 'none'`, and
`Cache-Control: no-store`.

| Endpoint | Purpose |
|---|---|
| `GET /admin/api/csrf` | Sets the `sog_csrf` cookie and returns the token |
| `POST /admin/api/login`, `POST /admin/api/logout` | Session cookie when an API key is set |
| `GET /admin/api/info` | Version, auth mode, server settings, upstreams (no secrets) |
| `GET /admin/api/status` | Live state: per upstream health, process, and the models it reports loaded; per model the gateway's state and last error; the resident large model. Read only, probes at most every 2 s |
| `POST /admin/api/models/{name}/load`, `/unload` | Warm or free one model (3.3, dashboard actions). 200 with `how`; 404 unknown model; 409 cannot unload (server started by hand, no `unload_path`); 502 the upstream refused; 503 it could not be reached or started |
| `POST /admin/api/upstreams/{key}/start`, `/stop` | Start an upstream that has a `launch` block (a one-model upstream goes through the large-model rule, 3.3; the answer has `resident`), or stop one the gateway launched (waits for running requests); 409 otherwise |
| `POST /ui/actions/{models,upstreams}/{target}/{action}` | The same actions for the dashboard's buttons: an HTML result and an `HX-Trigger: status-changed` header that refreshes the Overview |
| `GET /admin/api/config` | `models.yaml` as written (`raw`) and parsed, `sha` of the file, and `secrets`: where it holds values that look like secrets, which are replaced by a placeholder in `raw` and `parsed` (3.9). 409 when the gateway was not started from a file |
| `POST /admin/api/config/models` | `{"name", "backend", "upstream", "upstream_model", "large", "license", "description", "base": sha, "reload": true}`: add one model to the file, comments kept, then reload (3.9; `reload: false` saves only). `base` is optional; without it the staleness check is skipped. 200 with the saved path, backup and the reload result; 422 with the validation error, a field that is not one of these, or a secret-looking value; 409 the name exists or the file changed since `base` was read |
| `POST /ui/actions/config/models` | The Config page's Add model form: the same as `POST /admin/api/config/models`, answered with an HTML result (and the new `base` swapped into the form) and `HX-Trigger: status-changed` |
| `POST /admin/api/reload` | Load `models.yaml` again and apply it without a restart (3.5). 200 with what changed; 422 with the error when the file does not load or validate (nothing changes); 409 when the gateway was not started from a file |
| `GET /admin/api/inventory` | Model weights on disk (3.6): per repo the root, format, size, revisions, whether the download looks unfinished, and the configured models that use it; plus configured models whose weights are missing, with the `hf download` command |
| `POST /admin/api/inventory/delete` | `{"root": "hf" \| "lmstudio", "repo": "org/name", "confirm": true}` deletes one repo the scan found; without `confirm` it only answers what would be deleted. 404 not found by the scan; 403 not a real folder directly under its root |
| `GET /ui/partials/inventory`, `POST /ui/actions/inventory/delete` | The On disk page's tables and Delete button (the browser asks for confirmation first) |
| `GET /admin/api/hf/search` | Search the Hugging Face Hub (3.7): `q`, `format` (`gguf`, `mlx`, `safetensors`), `decision` (only repos with the Hub tag `decision-model`), `limit` up to 100. 200 with `results` (id, formats, license, downloads, likes, gated) and `token` (whether `HF_TOKEN` is set, never its value); 422 unknown format; 502 the Hub could not be reached |
| `GET /admin/api/hf/models/{org}/{name}` | One Hub repo: license, gated, private, files with sizes, weight sets (each GGUF quant with its split parts, or all `.safetensors` with the config, tokenizer and `.py` files they need) with a memory fit estimate, and the model card as sanitized HTML (`card=false` skips it). 403 gated without access; 404 not found or private; 422 not `org/name` as the Hub client accepts it |
| `GET /ui/partials/hf/search`, `GET /ui/partials/hf/model` | The Hugging Face page's results and model view |
| `GET /admin/api/downloads` | Download jobs, newest first (3.8): id, repo, files, `via` (`hf` or `router`), upstream and router model, state (`queued`, `running`, `paused`, `done`, `failed`, `cancelled`), bytes `todo` and `done`, `progress`, the files finished, and an error `detail`. In memory, cleared on restart |
| `POST /admin/api/downloads` | `{"repo": "org/name", "files": [...], "via": "hf" \| "router", "upstream": key, "confirm": true}`. Without `confirm`: the plan (size, bytes still to fetch, files already cached, free space, whether it is enough) and nothing starts. 200 with the job; 422 a file not in the repo, or a router download that is not one GGUF quant or names no `llama-router` upstream; 404/403 repo not found or gated; 409 another unfinished job has these files; 507 not enough free disk space |
| `POST /admin/api/downloads/{id}/{cancel,pause,resume}` | Cancel a job (files already finished stay); pause (router jobs only, partial files kept by the router); resume a paused, failed or cancelled job. 409 when the job's state does not allow it, or (resume) another unfinished job has its files |
| `GET /ui/partials/downloads`, `POST /ui/actions/downloads`, `POST /ui/actions/downloads/{id}/{action}` | The Downloads page's table (polled every 2 s) and buttons, and the Hugging Face page's Download buttons (the browser asks first) |
| `POST /ui/actions/reload` | The Config page's Reload button: the same, as an HTML result |
| `POST /admin/api/check`, `/check/{name}` | Send the canned request of `systemone-gateway check` to every model in config order, or to one, through the gateway's own `/v1/systemone` route (so it is logged and counted like any request). 200 with `results` (one object per model, as `check --json` prints it, whose `result` is `ok`, `missing`, `down`, `rejected` or `error`) and `counts` (how many of each); 404 unknown model; 409 while another check runs (one check at a time, one model at a time) |
| `POST /ui/actions/check`, `/check/{name}` | The Models page's Check all and Check buttons: the same, as an HTML table |
| `GET /admin/api/requests` | The last 500 `/v1/systemone` requests, newest first (`model`, `limit` up to 500): time, model, status, latency at the gateway, request id, error; plus per model over the buffer: count, errors (status 400 or more), error rate, p50 and p95 latency (nearest rank, failed requests included). In memory only, cleared on restart. Request bodies are kept only with `server.keep_request_bodies: true` |
| `GET /ui/partials/requests` | The Overview's request table and per-model latency, polled every 5 s |
| `GET /admin/api/logs` | Log files in `server.log_dir` (current and rotated, `gateway.log` first); nothing else on disk |
| `GET /admin/api/logs/{name}` | Last `tail` lines (at most 5000; continues into `name.1`, `name.2` for older lines), filtered by `level` (that level or worse), `model`, `status` (`200`, `4xx`), `q` (substring) |
| `GET /admin/api/logs/{name}/stream` | Server-sent events: one `data:` JSON string per line appended after connecting; follows rotation and truncation |
| `GET /ui/partials/logs` | The Logs page's lines; re-polled every 2 s while Follow is ticked |
| `GET /ui/partials/status` | The Overview's live tables, polled by htmx every 5 s |
| `GET /ui`, `/ui/models`, `/ui/logs`, `/ui/disk`, `/ui/hf`, `/ui/downloads`, `/ui/config` | Dashboard pages (Jinja2 + htmx); a sign-in form instead when a key is set and the browser has no session |
| `GET /ui/static/*` | htmx and the stylesheet, shipped in the package (`src/systemone_gateway/dashboard/static`); nothing is loaded from other hosts |

An upstream's optional `kind` (`llama-router`, `unsloth`, `omlx`) tells the status reader how to ask it what is
loaded: llama-server router `GET /models` (`status.value`), Unsloth Studio `GET /api/settings/systemone`
(`loaded_model`, `loading_model`), oMLX `GET /v1/models/status` (`loaded`, `is_loading`). Without `kind` only health
is shown. `ui_url` (default from `kind`) adds a link to the server's own UI. Reading status never launches,
loads or unloads anything.

A log `name` must be one of the files that `GET /admin/api/logs` lists: a plain file (not a symlink) directly in
`log_dir` whose name matches `*.log` or `*.log.N`. Files are opened with `O_NOFOLLOW`, so a `..` path, an absolute
path or a link swapped in later is a 404 or ends the stream. Request lines (`METHOD path status NNms model=x`)
are parsed from `gateway.log`; there is no separate request log.

Pages carry the CSRF token in `hx-headers`, and htmx is configured for the CSP (`allowEval: false`,
`includeIndicatorStyles: false`, `selfRequestsOnly: true`), so there is no inline script or style.

### 3.5 Config reload

`POST /admin/api/reload`, the Reload button on the Config page, or `SIGHUP` to the gateway process loads
`models.yaml` again (the file given with `--config`) and applies it without a restart
(`src/systemone_gateway/reload.py`). uvicorn handles only SIGINT and SIGTERM, so the gateway installs the SIGHUP
handler itself; the outcome of a SIGHUP reload is in `gateway.log`.

1. The file is loaded and validated as at start. If that fails, the running config is untouched and the error is
   returned (422) or logged.
2. The new registry is built. An upstream whose key and settings are unchanged is reused: its process, HTTP client
   and readiness stay, so a launched server keeps its pid. A model whose settings and upstream are unchanged is
   reused as is; one whose settings changed but whose upstream did not keeps its known state.
3. Under the one-large-model lock (3.3): if the resident large model was removed, changed or is no longer large, it
   is freed first, as an unload would. Then the new models and upstreams are swapped in. Requests that start after
   this use the new config; a removed model answers 404.
4. Upstreams that were removed, or whose settings changed, are retired: they never launch again (a request that
   picked one up before the swap gets 503), each waits for its running requests to finish, and then it is closed.
   One the gateway launched is stopped with its process group, and stopping waits until every process in that
   group has exited, not only the launcher; one started by hand is left running.
   A new upstream at the same address (host in any case, every loopback spelling as one host, and port, with the default port filled in) as a retired one with a `launch` block waits until every such retired
   upstream is stopped before its first health check, so it never adopts a process that is about to stop; a
   retired upstream started by hand is never stopped, so its replacement does not wait. Retirement keeps running
   if the reload is cancelled, and shutdown waits for it; an upstream that a later reload adds at that address
   still waits for it. A large-model request that was waiting for the lock when
   its model was replaced or removed gets 503 instead of starting the old backend.
   If the resident large model cannot be unloaded, the reload is refused and nothing changes, so the gateway
   never loses track of a model that is still in memory: 502 when the upstream refuses or cannot be reached, 409
   when it has no `unload_path` and was started by hand (unload it in that server's UI, then reload).
   A model that was small, is not known to be stopped (ready, loading, or in error), and becomes `large: true` is freed the same way before the swap,
   so it cannot stay loaded beside the next large model. Requests already running for such a model (a first load included) finish first;
   new requests for it wait while it is freed and then get 503
   (retry on the new config), so none can load it again on the small-model path in between. A dashboard start of an upstream counts as a running
   request, so retiring that upstream waits for the start to finish.
5. New or changed models with `start: eager` are started.

A reload applies `models`, `upstreams`, `server.default_model` and `server.keep_request_bodies`. The other server
settings (`host`, `port`, `log_dir`, `dashboard`, `allowed_hosts`) are read once at start; the response lists under
`restart_needed` those whose value in the file differs from the running one (a command-line override also shows up
there; new upstreams keep logging where the running ones do). Turning `keep_request_bodies` off also drops the
bodies already kept. The SIGHUP handler is installed before eager models start; a reload waits for that start. A reload that arrives while the gateway shuts down
gets 503, and shutdown waits for one already running. The response names the models added, removed and changed,
the upstreams added, removed, changed and stopped, and `freed` when the resident large model had to be freed.

Neither llama-server router mode nor LocalRouter covers this: router mode loads and unloads the GGUFs it knows
without a restart, but the gateway's routing table, upstreams and launch commands live in `models.yaml`, which only
the gateway reads.

### 3.6 Model inventory

The On disk page (`/ui/disk`) and `GET /admin/api/inventory` list the model weights in two roots: the Hugging Face
hub cache (`HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`, the folder `hf://` resolves to) and
LM Studio's `~/.lmstudio/models` (`<publisher>/<name>/`). The HF cache is read with
`huggingface_hub.scan_cache_dir`; a repo folder it cannot read, such as `refs/main` without `snapshots/` after an
interrupted download, is listed as incomplete, as is one with `.incomplete` blobs. Format is from file names
(`.gguf`; `.safetensors`), and MLX is a guess: "mlx" in the repo name or an mlx-lm `quantization` block in
`config.json`.

A configured model uses a repo when its upstream's runtime `model` names it, an `hf://` reference in a launch
command or options names it, `presets` maps its llama-server router name to it (repo and file; only on an upstream whose `kind` is
`llama-router` or unset), or an oMLX upstream
names it as `org--name`. Models served by Unsloth Studio name no repo, so they are not matched. A model counts
as missing unless the weights are where its loader looks: an `hf://` reference or a runtime `model` only in the HF
cache, at its revision (`main` when none is given) and with its file when it names one; a router GGUF in either
root, as `presets` finds it.

Delete takes a root and a repo id and removes only an entry the scan returned, by the path the scan found: an HF
repo through huggingface_hub's delete strategy (refused if it would touch another repo), an incomplete HF folder or
an LM Studio folder with a recursive delete, after checking it is a real directory directly under its root (no
symlink, no `..`). Symlinked folders are not listed as deletable entries. Deleting weights an upstream has loaded
does not unload them; unload the model first.

### 3.7 Hugging Face browser

The Hugging Face page (`/ui/hf`) searches the Hub with `huggingface_hub.HfApi` (`list_models`, `model_info`) from
the gateway process, so no token reaches the browser. The only token used is `HF_TOKEN` from the gateway's
environment; without it the client sends none (a login saved by `hf auth login` is not used), so public repos work
and a gated repo answers with a message saying to accept its terms and set `HF_TOKEN`. The model card (`README.md`)
is read over HTTPS without writing to the HF cache, its YAML front matter is dropped, and it is rendered with
markdown-it in CommonMark mode with raw HTML off: HTML in a card is shown as text, and `javascript:`, `vbscript:`
and `file:` links are not made into links. The dashboard's CSP keeps images and scripts from other hosts out.

The memory fit is an estimate and is labelled as one: weights times 1.15 (KV cache and buffers, a rough factor)
against 75% of physical memory, the upper end of what macOS lets the GPU wire by default. "Decision models only"
keeps repos with the Hub tag `decision-model` (Kev, its GGUFs and Clef carry it; the search text only matches repo
names); the page also lists the decision repos the gateway knows (the router GGUFs in
`presets` and the repos the config refers to, 3.6). Each weight set has a Download button (3.8).

### 3.8 Downloads

A download job fetches chosen files of one Hub repo; what may be fetched is checked against the repo's file list
from `model_info`. The whole job uses the commit `main` pointed to when it was planned: cache checks look in that
snapshot (not through a local `refs/main` that may name an older one), every file is fetched at it, and once all
are in (fetched now or already cached), `refs/main` is pointed at it so the config's `hf://org/name` references find the download. There are two ways, and the gateway
re-implements neither:

- `via: router`, for one GGUF quant and an upstream with `kind: llama-router` that a model uses. The gateway calls
  llama-server's own API (llama.cpp `tools/server/README.md`, router section): `POST /models` with
  `{"model": "org/name:TAG"}` starts it (the tag comes from the file name, such as `Q4_K_M`; the plan counts every part of that quant,
  since the router fetches them all), `GET /models`
  (`status.value` `downloading`) is read once a second for the state, byte progress comes from the
  `download_progress` events on `GET /models/sse` (llama-server 1.2.0 sends no numbers in `GET /models`; a
  `status.progress` there is read too when present), `POST /models/unload` pauses it (the router keeps the
  partial files and lists it as `incomplete`; posting it again resumes), and `DELETE /models` cancels it. The
  router starts first if it has a `launch` block. Unless the router's `LLAMA_CACHE` says otherwise, the file lands
  in the Hugging Face cache (seen with llama-server 1.2.0), so files already there are not counted as to fetch.
  When the router's `launch.env` sets `LLAMA_CACHE`, nothing is counted as cached and free space is read on that
  folder's volume (a router started by hand is assumed to use the HF cache). A job keeps talking to the router
  upstream it started on, so after a config reload puts another server under the same key, its cancel never
  reaches that other server.
- `via: hf`, for anything else. `huggingface_hub.hf_hub_download` puts each file in the Hugging Face cache, run by
  `python -m systemone_gateway.fetch` in its own process group so the event loop never waits on it. Its command
  line is fixed in the code plus the checked repo, revision and file names, with no shell; `HF_TOKEN` reaches it
  through the environment only. Progress is the finished files plus the size of the partial files
  huggingface_hub is writing. Cancel sends SIGINT to the process group (huggingface_hub then removes its partial
  file), then SIGKILL after 10 s. Files already in the cache are skipped, so resume fetches only the rest;
  huggingface_hub 1.x does not continue a partial file, so a file stopped halfway starts over.

One job runs at a time; later ones queue. Before a job is made, free space on the target volume (the Hugging Face cache's, or the router's `LLAMA_CACHE`) must be at least the bytes
still to fetch plus 2 GiB plus 5%, or it is refused with 507. The check runs again when a queued or resumed job
starts, since an earlier job may have used the space. A router job keeps its slot through failed progress polls
for 30 s; after that it asks the router to pause the download (partial files kept) and is marked failed, so
nothing keeps downloading unseen. Jobs are kept in memory: they survive a page reload
but not a gateway restart. On shutdown the gateway stops running fetch processes with their process group.

### 3.9 Config editor

The Config page shows the file the gateway was started from, as written and as the running config, and adds
models to it (`src/systemone_gateway/configedit.py`). It does not edit the file freely: that stays with the
operator's editor and the Reload button (3.5).

- **Adding a model** takes only `backend`, `upstream`, `upstream_model`, `large`, `license` and `description`.
  Upstreams, `launch` commands and runtimes are not settable from a request, so what the gateway runs still comes
  only from the file as its owner wrote it (SECURITY.md).
- **Comments are kept.** The model is added with ruamel.yaml in round-trip mode, which keeps comments, key order
  and quoting of the rest of the file.
- **Checks before saving:** the whole new file must pass the same validation as loading it (the pydantic `Config`,
  then the cross-checks and backend checks), the name must be new, and no value may look like a secret (known token
  prefixes such as `hf_`, keys such as `HF_TOKEN` or `api_key` with a literal value, `--api-key VALUE` in a
  command). Secrets belong in an environment variable named by `token_env`. Any failure changes nothing.
- **Saving** writes a temporary file next to the real one, renames it over the original (a symlinked
  `models.yaml` stays a link), and keeps the previous file as `models.yaml.bak`. `base`, the `sha` the page read,
  guards against overwriting a file changed in an editor meanwhile (409). Then the file is reloaded as in 3.5, so
  the model answers without a restart.
- **Prefill:** the Downloads page (a finished job) and the On disk page (a repo no model uses) link to the form
  with the repo filled in. For a GGUF on a `llama-router` upstream it suggests `upstream_model` `org/name:TAG`, the
  name llama-server 1.2.0's router lists a model under after downloading it, so no preset entry is needed. For a
  router started from a preset file, the response says to add a section there; `systemone_gateway.presets` writes
  one only for the decision GGUFs it knows.
- **Shown values:** values that look like secrets are replaced by a placeholder in both views, and while the file
  holds one the page says so and adding a model is refused until it is moved to the environment. The raw text is
  also scanned line by line, comments included, so a commented-out `HF_TOKEN: ...` or `--api-key ...` is redacted
  too. If the redacted
  text does not parse back to exactly the redacted values (a secret written with quote escapes or folding), the
  text is withheld and only the parsed view is shown. A file that does
  not parse is not shown at all (secrets cannot be found without a parse), and YAML errors give only the line,
  column and problem, never the quoted source lines.

## 4. Target models

Tested through the gateway on an Apple Silicon Mac (128 GB) on 2026-12-12, with real weights (`systemone-gateway check` and
`systemone-gateway bench`, see [BENCH.md](BENCH.md)):

| Public name | Served by | Status | License |
|---|---|---|---|
| kev-4b, clef, nimble-9b-v3, laya, kev-9b | Unsloth Studio | ok | Apache-2.0; nimble CC BY-NC 4.0 |
| kev-4b-gguf | llama-server router, ggml-org/Kev-4B-GGUF Q8_0 | ok | Apache-2.0 |
| knowline-31b | PelaAI front end on transformers (Metal), PelaAI/KnowLine-31B-Gen2 bf16 | ok (2026-12-18) | Apache-2.0 |
| glide-27b | glide-mlx server, netprojects/GLiDE-27B-MLX-8bit | ok | Fastino Community License |
| knowline-12b | `systemone_gateway.wrap` + knowline_mlx.py, sergolsub/knowline-12B-MLX-8bit | ok | Apache-2.0 |
| kev-9b, laya, clef, nimble GGUFs | llama-server router | configured, not run (GGUFs not downloaded) | as above |
| kev-4b-mlx | kev.serve (MLX) | ok (2026-12-18) | Apache-2.0 |

## 5. Open questions

1. Should the gateway normalise extras (for example map laya's `route` onto every model), or only pass them through? v0.1 passes through.
2. Overlap: llama-server's router and LocalRouter already route `/v1/systemone` by model name. This gateway's value is one front door across *different* runtimes (Unsloth, llama.cpp, MLX, custom front ends). If everything ends up as GGUF, the router alone may be enough.
3. Memory budget on the target Mac for large models served outside llama.cpp.
3. Bind to 127.0.0.1 only, or to the LAN? v0.1 binds to localhost; set `SYSTEMONE_GATEWAY_API_KEY` before binding wider.
