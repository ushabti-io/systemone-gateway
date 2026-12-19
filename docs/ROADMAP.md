# Roadmap

This file is the plan. GitHub issues are the tasks: every piece of work below has an issue, and each release is a
milestone. When the plan changes, change this file in the same PR as the issues.

## Where we are: 0.1.0 (released 2026-12-13)

- `POST /v1/systemone` and `GET /v1/models` ([SPEC.md](SPEC.md)), routing by `model` to Unsloth Studio, a
  llama-server router, the KnowLine front end, glide-mlx, kev.serve and models wrapped with `systemone_gateway.wrap`.
- Upstreams launched on first request; one large model resident at a time (SPEC 3.3).
- `systemone-gateway check` and `systemone-gateway bench`; file logs in `logs/`.
- Nine models tested for real on an Apple Silicon Mac ([BENCH.md](BENCH.md)). Published on PyPI.

In flight: oMLX as an upstream (PR #10, draft).

## How we work

- **Issues are tasks.** Each issue states its scope and has acceptance criteria as a checklist. A PR closes one
  issue (`Closes #n`) and says whether it was tested against real models or only the fake upstream.
- **Milestones are releases.** `v0.2.0: dashboard` is the current one. Epics use the `tracking` label and list
  their sub-issues in order.
- **Labels:** `area: dashboard`, `area: gateway`, `area: upstreams`, `area: models`, `security`, `needs decision`
  (blocked on the maintainer), plus GitHub's defaults (`bug`, `enhancement`, `documentation`, ...).
- **Check before building** (CONTRIBUTING.md): if llama-server's router, LocalRouter or an upstream already does
  it, reuse or link to it and say so in the issue.

## Next: 0.2.0, web dashboard

Tracking issue: #25. Milestone: `v0.2.0: dashboard`.

Goal: one local page to see and control the gateway: which upstreams and models are up and loaded, their logs,
and which models are on disk, plus finding, downloading and configuring new ones from Hugging Face.

### What already exists (checked 2026-12-13)

| Tool | What it already offers | Consequence for the dashboard |
|---|---|---|
| llama-server router mode | `GET /models` with per-model status (`loaded`, `unloaded`, `loading`, `downloading`, `incomplete`) and memory estimates; `POST /models/load`, `POST /models/unload`; `POST /models` downloads from Hugging Face with progress on `GET /models/sse`; `DELETE /models` removes from its cache (llama.cpp `tools/server/README.md`, master) | For GGUFs, proxy these. Do not write a second GGUF downloader or loader. |
| oMLX | Admin dashboard at `/admin`: load and unload, Hugging Face search and download (MLX and GGUF), benchmarks; logs in `~/.omlx/logs/server.log` (oMLX README) | Link to it; show its status once PR #10 lands. |
| Unsloth Studio | Hub search and download manager in its own UI, scans HF, LM Studio and Ollama caches (DeepWiki summary of `unslothai/unsloth`); `POST /api/settings/systemone/unload` (already used) | Link to it; reuse its unload route. |
| LocalRouter (desktop app, [localrouter.ai](https://localrouter.ai), [LocalRouter/LocalRouter](https://github.com/LocalRouter/LocalRouter), AGPL-3.0; bundle `ai.localrouter.app` 0.0.207 on the maintainer's Mac) | OpenAI-compatible gateway on localhost:3625 across cloud and local providers, keys in the OS keychain, and a Monitor view of every proxied request with tokens and cost (localrouter.ai). Routes `/v1/systemone` by model name (project notes). No model downloads or load/unload of local runtimes found. | Treated as a plain upstream; link to its app for its own request log. Its Monitor overlaps with #17 only for traffic that goes through LocalRouter. |

None of them sees across runtimes, and none manages the gateway's own logs and config or the models served by
`wrap` and glide-mlx straight from the HF cache. That gap is what the dashboard fills; it stays thin and delegates
to each upstream's own API where one exists.

### Security

The gateway binds to 127.0.0.1, but that alone does not protect a dashboard that can download files and edit
config: any web page in the user's browser can send requests to localhost (CSRF), and DNS rebinding can make a
remote page look like it is on localhost. So the admin API (#12) comes before any feature and requires:

- a Host header allow-list (loopback names and the configured host);
- a same-origin `Origin` plus a CSRF token on every state-changing request;
- the dashboard off when bound to a non-loopback address unless `SYSTEMONE_GATEWAY_API_KEY` is set;
- no secrets in files or responses: tokens stay in env vars named by `token_env`; `HF_TOKEN` is read server side
  only;
- log access limited to files in `log_dir`, and cache deletes limited to the scanned cache roots.

### Phases

| Phase | Issues | Done when |
|---|---|---|
| 0. Decide and secure | #11 stack and hosting (decided), #12 admin API with local-only guard | Decisions recorded below; guard tests pass |
| 1. See the server | #13 shell, #14 overview (upstreams, models, residency), #16 logs with live follow, #17 recent requests and latency | Overview and logs work against real upstreams on the Mac |
| 2. Control the server | #15 load, unload, restart; #22 config reload without restart; #23 check from the UI | Load and unload of a llama-router model and clef verified on the Mac |
| 3. Models from Hugging Face | #18 local inventory, #19 Hub browser, #20 downloads with progress, #21 config editor | A model found on the Hub can be downloaded, added to models.yaml and answer a request without restarting |
| Wrap up | #24 docs and security model | README, SPEC and CHANGELOG updated; release 0.2.0 |

### Decisions

Decided 2026-12-13 (#11):

1. The gateway serves the dashboard itself at `/ui`, with its API under `/admin/api`, on the same port (8700).
2. Server-rendered pages (Jinja2 + htmx), assets vendored in the wheel; no Node build step.

3. On by default on loopback; off on other binds unless an API key is set (#12, implemented).

## Later (not scheduled; candidates for 0.3)

- Finish oMLX support (PR #10).
- Download and run the decision GGUFs not yet tried (kev-9b, laya, clef and nimble GGUFs); finish the
  GLiDE-mlx-8bit download.
- A GitHub Release page per tag, generated from CHANGELOG.md.
- SPEC open questions: normalising extras across models; binding to the LAN with an API key.
- Bench from the dashboard (left out of #23): a long run that needs a background job with progress, like the
  download jobs of #20.
- A memory budget for large models served outside llama.cpp (glide-mlx, wrap), beyond the one-large-model rule.
