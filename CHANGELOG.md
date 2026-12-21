# Changelog

## Unreleased: 0.2.0, web dashboard

The gateway now serves a dashboard at `/ui` and an admin API at `/admin/api` (milestone `v0.2.0: dashboard`,
tracking issue #25). It is on by default for a localhost bind and guarded by a Host allow-list, an Origin check and
a CSRF token, and the API key when one is set; `--no-dashboard` or `server.dashboard: false` turns it off. See the
README's Dashboard section and SPEC 3.4 to 3.9. The version number changes when 0.2.0 is tagged.

- Dashboard docs (#24): a README Dashboard section with screenshots, how to turn it off and how it is secured;
  SPEC 3.4 links the threat model in SECURITY.md, which now covers cache deletes and Hub access.
- Config editor (#21): the Config page shows `models.yaml` as written and the running models and upstreams, and an
  Add model form saves a new model into the file with its comments kept, keeps the previous file as
  `models.yaml.bak`, and reloads it, so the model answers without a restart. Finished downloads and unused repos
  on the On disk page link to the form, prefilled. `GET /admin/api/config` and `POST /admin/api/config/models`.
  Only model fields can be set; secret-looking values are refused and redacted (SPEC 3.9). Adds the `ruamel.yaml`
  dependency.
- Downloads with progress (#20): Download buttons on the Hugging Face page and a Downloads page with progress,
  cancel, pause and resume; `GET /admin/api/downloads`, `POST /admin/api/downloads` (without `confirm` it only
  plans: sizes, files already cached, free space). A GGUF can go through a `llama-router` upstream, which downloads
  it with its own API; everything else goes into the Hugging Face cache through `huggingface_hub` in a separate
  process. One job at a time; refused with 507 when free disk space is short (SPEC 3.8).
- Run `systemone-gateway check` from the dashboard (#23): Check and Check all buttons on the Models page, and
  `POST /admin/api/check` (all models) or `/admin/api/check/{name}`. It shares `check.py`'s canned request and
  classification and sends it through the gateway's own `/v1/systemone`, one model at a time; a second check
  while one runs gets 409. Bench from the dashboard is not included.
- Hugging Face browser (#19): the Hugging Face page searches the Hub (format filter, decision models only) and
  shows a repo's license, files, weight sets with a memory fit estimate, and its model card rendered with raw HTML
  off. `GET /admin/api/hf/search` and `/admin/api/hf/models/{org}/{name}`. Only `HF_TOKEN` from the environment is
  used, and only by the gateway (SPEC 3.7). Adds the `markdown-it-py` dependency.
- Local model inventory (#18): an On disk page and `GET /admin/api/inventory` list the repos in the Hugging Face
  cache and `~/.lmstudio/models` with format, size, revisions, unfinished downloads and the configured models that
  use each, and flag configured models whose weights are missing with the `hf download` command. Delete (after a
  confirmation) removes only a folder the scan found (SPEC 3.6). `huggingface_hub` is now a core dependency.
- Starting an upstream from the dashboard now follows the one-large-model rule when that upstream serves one model
  (#41). Such a server may load its model as it starts (`wrap` does), so a large one frees the resident large model
  first and is recorded as resident, and the model shows `ready`; before, it could sit in memory beside the resident
  one, and a reload that made it large skipped freeing it. The start response gains `resident`.
- Two upstream keys at one address count as one server everywhere (#41): a reload's replacement at
  `localhost:8791` now waits for a retired launched upstream at `127.0.0.1:8791` to stop, and the one-large-model
  rule leaves switches between two hand-started keys at one address to that server.
- The repository moved to the ushabti-io organization: https://github.com/ushabti-io/systemone-gateway. Project
  URLs in `pyproject.toml`, the README and SECURITY.md point there. GitHub redirects the old address.
- Reload `models.yaml` without a restart (#22): `POST /admin/api/reload`, a Reload button on the Config page, or
  `SIGHUP`. A file that does not load or validate changes nothing (422 with the error). Unchanged upstreams keep
  their processes; removed or changed upstreams the gateway launched are stopped after their running requests
  finish; a removed resident large model is freed first. Applies models, upstreams, `server.default_model` and
  `server.keep_request_bodies`; other server settings are reported under `restart_needed` (SPEC 3.5).
- Runtimes: an upstream can name how it is served (`runtime: knowline`, `model: PelaAI/KnowLine-31B-Gen2`) instead of
  spelling out its launch command, health path and unload path. Built in: `unsloth`, `omlx`, `llama-router`,
  `knowline`, `glide`, `kev` and `wrap`; packages can add more through the `systemone_gateway.runtimes` entry point
  group. New command `systemone-gateway runtimes`. Existing configs work unchanged.
- A config where two upstreams share an address and either launches a server is now refused, since the second would
  send its requests to the first one's process. Every loopback spelling (`localhost`, `127.x`, `::1`) counts as one
  address, and a model's inline `base_url` counts too. Fix: give each launched upstream its own `port`.
- `hf://org/name[@revision][/file]` in a launch command or `cwd` is the path in the local Hugging Face cache. Missing
  weights, or a launch folder that does not exist, are now named in the error.
- `models.example.yaml`: `knowline-31b` is now KnowLine-31B-Gen2 (PelaAI/KnowLine-31B-Gen2, bf16), served by the
  front end in its own repo on transformers and Metal. The Gen1 GGUF entries (`knowline-31b` on Q4_K_S and
  `knowline-31b-q8`) are gone. Results in docs/BENCH.md.
- An upstream's 409 (Unsloth Studio `gpu_busy`) is documented in SPEC 3.2: the gateway answers 503 with the
  upstream's message and a hint to free what that server holds (#34).
- Load, unload, start and stop from the dashboard (#15): buttons on the Overview and Models pages (stop asks for
  confirmation), and `POST /admin/api/models/{name}/load|unload` and `POST /admin/api/upstreams/{key}/start|stop`.
  Load applies the one-large-model rule as a request would; unload uses `unload_path` or stops an upstream the
  gateway launched, and answers 409 when neither is possible. New upstream option `load_path` (llama-server
  router: `/models/load`). Each action is logged. Unauthenticated POSTs under `/ui` now get 401.
- A large model whose start fails is no longer recorded as resident, so the next switch does not try to free it.
- An upstream that is running but answers its health check with 401 or 403 is reported as such ("check
  UNSLOTH_TOKEN") instead of "not answering".
- Recent requests on the Overview (#17): the last 500 `/v1/systemone` requests kept in memory (time, model,
  status, latency, request id, error) and, per model, request count, p50 and p95 latency and error rate. Refreshes
  every 5 s; request ids link to their lines on the Logs page. New `GET /admin/api/requests`. Request bodies are
  not kept unless the new `server.keep_request_bodies` is true.
- Logs page (#16): pick `gateway.log` or an upstream's log, tail 200 to 5000 lines (older lines come from the
  rotated files), filter by level, model, status class and text, and Follow to refresh every 2 s. Request lines link
  to the model's row on the Models page. New `GET /admin/api/logs`, `/admin/api/logs/{name}` and a server-sent
  events stream at `/admin/api/logs/{name}/stream`. Only files listed in `log_dir` can be read. Says so when file
  logging is off.
- Successful `GET`s of `/ui/static/*` and `/ui/partials/*` are logged at DEBUG instead of INFO, so dashboard
  polling does not fill `gateway.log`. Errors there are still logged as warnings.
- Overview shows live state (#14): each upstream's health (up, starting, exited, stopped, down), the process the
  gateway launched, and the models the upstream reports loaded (llama-server router, Unsloth Studio, oMLX, chosen
  with the new optional `kind` on an upstream); each model's gateway state and last error; the resident large model.
  Refreshes every 5 s. New `GET /admin/api/status`; new upstream options `kind` and `ui_url`.
- Dashboard shell at `/ui` (#13): Overview, Models, Logs, Hugging Face and Config pages with navigation and a
  sign-in form when an API key is set. Jinja2 templates and htmx 2.0.11 (0BSD) are shipped in the wheel; nothing
  loads from a CDN. New dependency: `jinja2`. Overview and Models show configuration only; live state and the
  other pages follow in later issues.
- Admin API foundation for the dashboard (#12): `/admin/api` and `/ui` behind a local-only guard (Host allow-list,
  Origin and CSRF token checks, API key or session cookie when a key is set, off on non-loopback binds without a
  key). New config `server.dashboard`, `server.allowed_hosts`; new flag `--no-dashboard`. See SPEC 3.4.
- oMLX as an upstream. oMLX (the macOS app, 0.8.5) serves `POST /v1/systemone` itself, for Clef, OpenJev,
  Decision 3.0 and LiquidAI d1 with their decision heads and for chat models from option-letter probabilities, so
  it needs only a config entry; `models.example.yaml` has one, with `clef-omlx` on `mlx-community/clef-4bit`.
- An upstream that reports an error as HTTP 200 with an OpenAI error body (oMLX, after its 2 s keepalive grace
  period) now gets the same handling as that error's status, with the upstream's message, instead of a 502
  "response has no `answers` object". A 413 from an upstream becomes 422.
- `unload_path` may contain `{model}`, replaced by the URL-quoted upstream model (oMLX: `/v1/models/{model}/unload`).

## 0.1.0 (2026-12-13)

First release. Developed as `usos`; renamed to `systemone-gateway` (import package `systemone_gateway`) before release,
because USOS is the name of a widely used university records system and its public API.

- One endpoint, `POST /v1/systemone`, and `GET /v1/models` (docs/SPEC.md). The request's `model` field picks the model.
- Routes to servers that already speak System One: Unsloth Studio, llama-server in router mode, the KnowLine
  front end, glide-mlx and kev.serve. Upstreams with a `launch` command start on the first request.
- `systemone_gateway.wrap` serves a model that ships Python inference code but no server (KnowLine-12B MLX).
- One-large-model rule: models marked `large: true` are kept to one in memory; the gateway unloads (llama-server
  router, Unsloth Studio) or stops the previous one first.
- `systemone-gateway check`: one canned request per model, reported as ok / missing / down / rejected.
- `systemone-gateway bench`: the same labelled questions to every model, with accuracy, calibration and latency.
- Tested for real on Apple Silicon with kev-4b, kev-4b-gguf, kev-9b, laya, nimble-9b-v3, clef, glide-27b,
  knowline-12b and knowline-31b.
