# AGENTS.md

Instructions for coding agents (Codex, Copilot, Claude Code and others) that change or review this repository.
Claude Code loads this file through `CLAUDE.md`.
Humans should read [CONTRIBUTING.md](CONTRIBUTING.md) first; this file adds the details an agent needs. Security
policy and threat model: [SECURITY.md](SECURITY.md).

## What this is

systemone-gateway is a local HTTP gateway, written in Python with FastAPI. It serves one API, `POST /v1/systemone`
and `GET /v1/models` (defined in [docs/SPEC.md](docs/SPEC.md)), on `127.0.0.1:8700` by default, and routes each
request by its `model` field to an upstream server that already speaks System One (llama-server in router mode,
Unsloth Studio, glide-mlx, the KnowLine front end, kev.serve). Models without a server are wrapped in their own
process by `systemone_gateway.wrap`. The target machine is an Apple Silicon Mac (MLX and GGUF via Metal); CI runs on
Linux without any model.

## Layout

| Path | What it holds |
|---|---|
| `src/systemone_gateway/app.py` | The FastAPI app: `/v1/systemone`, `/v1/models`, `/healthz`, optional API key |
| `src/systemone_gateway/schema.py` | Request shapes and response checks, mirroring `kev/api.py` in jaredpalmer/kev |
| `src/systemone_gateway/config.py` | Loads `models.yaml` (`upstreams`, `models`, `server`) |
| `src/systemone_gateway/runtimes.py` | Runtimes: named recipes that fill in an upstream's settings; built-ins and plugin entry points (SPEC 3.1) |
| `src/systemone_gateway/backends/` | `systemone_http` (proxy to an upstream), `upstream` (launch, health, stop), `mock` |
| `src/systemone_gateway/admin.py` | Dashboard (`/ui`) and admin API (`/admin/api`) behind the local-only guard (SPEC 3.4) |
| `src/systemone_gateway/dashboard/` | Dashboard pages: Jinja2 templates, vendored htmx and CSS (`static/VENDORED.md`) |
| `src/systemone_gateway/logview.py` | Logs page reads: list, tail and follow files confined to `log_dir`, line filters |
| `src/systemone_gateway/inventory.py` | On disk page reads: model weights in the HF cache and LM Studio folder, deletes confined to them |
| `src/systemone_gateway/hub.py` | Hugging Face page: Hub search and model info from the gateway, sanitized model cards, memory fit estimate |
| `src/systemone_gateway/downloads.py`, `fetch.py` | Download jobs: llama-server router API for GGUFs, else `huggingface_hub` in a separate process; disk space check |
| `src/systemone_gateway/configedit.py` | Config page: show `models.yaml` (secrets redacted), add a model with comments kept, atomic save with `.bak` |
| `src/systemone_gateway/recent.py` | Recent `/v1/systemone` requests in a bounded in-memory buffer, per-model latency summary |
| `src/systemone_gateway/status.py` | Live state for the dashboard: upstream health, loaded models, residency (read only) |
| `src/systemone_gateway/residency.py` | The one-large-model rule (SPEC 3.3) |
| `src/systemone_gateway/wrap.py` | Serves a Python decision class as a System One server |
| `src/systemone_gateway/check.py`, `bench.py` | `systemone-gateway check` and `bench` CLIs |
| `src/systemone_gateway/presets.py` | Writes a llama-server router preset for decision GGUFs on disk |
| `src/systemone_gateway/logs.py` | `logs/gateway.log` and one log per launched upstream |
| `tests/` | pytest suite; `fake_upstream.py` is a stdlib System One server, `fixtures/` holds toy deciders |
| `docs/SPEC.md`, `docs/ROADMAP.md`, `docs/BENCH.md` | Contract and architecture, plan, benchmark results |
| `models.example.yaml` | Example config; the real `models.yaml` is git-ignored |

## Commands

```bash
uv sync                      # Python 3.11+, installs the dev group (pytest)
uv run pytest -q             # the whole suite; CI runs this on Python 3.11 and 3.13
uv run pytest tests/test_gateway.py -k name   # one file or test while iterating
uv run systemone-gateway --config models.yaml # run the gateway (needs a models.yaml)
```

There is no separate linter or formatter in CI. Match the style of the file you edit.

The `mlx` extra (`uv sync --extra mlx`) only installs on Apple Silicon. Do not add it to CI and do not make the core
package import MLX.

## Rules for changes

- **The contract is fixed.** `POST /v1/systemone` and `GET /v1/models` as in docs/SPEC.md; the request's `model`
  field picks the model. Do not invent a new request format, new required fields, or a second inference endpoint.
  If a change needs the contract to move, stop and open an issue instead.
- **Check before building.** llama-server's router mode, LocalRouter and the upstreams themselves already do a lot
  (routing by model name, LRU loading, downloads, unload). Before adding a gateway feature, check whether one of
  them covers it, and say what you found in the PR.
- **No secrets in files.** Tokens come from environment variables named by `token_env` in the config, and the
  gateway key from `SYSTEMONE_GATEWAY_API_KEY`. Never write a token into code, config, tests, docs, logs or API
  responses. Do not commit `models.yaml`, `.env*`, `llama-presets.ini` or `logs/` (all git-ignored).
- **Localhost by default.** Keep `127.0.0.1` as the default bind for the gateway and for `wrap`. Anything that
  widens exposure needs a reason in the PR and must keep the guards described in SECURITY.md.
- **Tests run without models.** New behaviour gets a test against `tests/fake_upstream.py` or a toy decider in
  `tests/fixtures/`. Tests must not need a GPU, MLX, Metal, network access or model downloads.
- **Say how it was tested.** In every PR, state plainly whether the change ran against a real model (which model,
  which upstream, what machine) or only against the fake upstream and stubs. Do not describe a stub run as a real
  run. Real MLX and Metal runs happen only on an Apple Silicon Mac.
- **Adding a model:** an entry in `models.example.yaml` with a short `license` label from the model's Hugging Face
  repo, a row in the README license table, and a SPEC section 4 row if it needs a new upstream.
- **Keep docs in step.** A behaviour change updates SPEC.md (if the contract or architecture is affected), the
  README (if usage changes) and the "Unreleased" part of CHANGELOG.md.
- **Writing style:** plain prose, no em-dashes; back claims with a source, a test or stated reasoning. No personal
  names, home-directory paths or machine names in committed files.
- **Scope:** small PRs that close one issue (`Closes #n`). Do not reformat unrelated code.

## Code Review Rules

These rules are for automated and human reviewers of pull requests. Flag a violation as a high-priority finding.
Leave style and formatting nits alone unless they hide a bug.

### Contract

- Flag any change that adds a request format, a new inference endpoint, or a new required request field, or that
  changes the shape of `/v1/systemone` or `/v1/models` responses without a matching SPEC.md change and linked issue.
- Flag code that answers with a model other than the one named in `model` (or the configured default when `model`
  is omitted), or that reports the upstream's internal model name instead of the public one.
- Flag changes to upstream error mapping (SPEC 3.2: upstream 400/422 become 422, 501 stays 501, connection
  failure is 503) that are not reflected in SPEC.md and tests.

### Security

- Flag any secret written to a file, log line, test fixture, exception message or HTTP response. Tokens must be
  read from the environment variable that `token_env` names, at the point of use.
- Flag a default bind other than `127.0.0.1`, and any `/v1/*` route (or admin route other than login) that is reachable without
  the API key when `SYSTEMONE_GATEWAY_API_KEY` is set. `/healthz` is open on purpose.
- Flag key or token comparisons that do not use a constant-time compare (`hmac.compare_digest`).
- Dashboard and admin routes (`/ui`, `/admin/api/*`): flag any route that skips the Host allow-list, any
  state-changing method (POST, PUT, PATCH, DELETE) without the same-origin `Origin` check and CSRF token, any
  CORS header, and any change that turns the dashboard on for a non-loopback bind without an API key.
- Flag file access driven by request input that is not confined to its root (logs to `log_dir`, cache deletes to
  the scanned cache roots), including `..` and symlink escapes.
- Flag new ways to run commands or import code: upstream `launch` commands, runtimes and `wrap --module` must come only from
  the local config or command line, never from a request body. No `shell=True`.

### Processes and resources

- Flag launched upstreams that are not stopped with their process group on shutdown, or that can be started twice
  for concurrent first requests.
- Flag changes to the one-large-model rule (`residency.py`) that let two `large: true` models be resident at once,
  that make small models wait on a large-model switch, or that cut off requests already running on the upstream
  being freed.
- Flag blocking calls (sync HTTP, `time.sleep`, model inference) on the event loop in async code; `wrap` runs model
  calls on its single worker thread on purpose.

### Tests and evidence

- Flag behaviour changes without a test, and tests that need a real model, GPU, MLX, network or download.
- Flag a PR description that claims real-model results without naming the model and upstream, or that does not
  say whether it was tested against a real model or only the fake upstream.

## Claude review

Extra calibration for Claude Code Review and the local `/code-review` command, which read this file through
`REVIEW.md` (on the protected default branch only). The rules above still apply.

- **Important** means a violation of the Code Review Rules above, a bug that changes a response, status code or
  process lifecycle, or a secret that can leak. Everything else is a **Nit** at most.
- Report at most three Nits per review.
- Back each finding with a `file:line` citation and, for behaviour claims, the input that triggers it. Do not infer
  behaviour from a name alone.
- Do not report: formatting or naming (no linter runs in CI), `uv.lock` changes, measured numbers in
  `docs/BENCH.md`, or wording in docs unless it is wrong or contradicts SPEC.md or SECURITY.md.
- Docs-only PRs: check that commands, paths, routes and env var names they mention exist in the code, and that
  they do not contradict SPEC.md, SECURITY.md or this file.
- Pre-existing problems outside the diff are worth one summary line, not inline comments.
