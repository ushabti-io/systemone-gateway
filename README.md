<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/header-dark.png">
  <img alt="systemone-gateway: one local endpoint for decision models. An Ushabti tool." src="docs/brand/header-light.png" width="100%">
</picture>

# systemone-gateway

## Overview

There is no one standard used to run the various system one / decision models.

Examples:

- <https://huggingface.co/sergolsub/knowline-12B-MLX-8bit/blob/main/knowline_mlx.py>
- <https://github.com/internet-projects/glide-mlx>

While others can run using unsloth model server:

- jaredpalmer/kev-4b
- ConvaiInnovations/laya
- Cloudflare/clef
- bespokelabs/Bespoke-Nimble-9B-v3

This project aims to create a unified way to server various decision models through a single endpoint.

## Status

- One endpoint, `POST /v1/systemone` (TypeSafe System One shapes). Each request picks its model with `model`; `GET /v1/models` lists them.
- The gateway routes to servers that already speak System One: Unsloth Studio, llama-server (router mode, native decision GGUFs), the KnowLine front end, the glide-mlx server (GLiDE 27B), kev.serve (MLX) and oMLX. It can launch them on demand.
- `systemone_gateway.wrap` serves a model that ships inference code but no server (KnowLine-12B MLX's `knowline_mlx.py`). Through the `wrap` runtime, uv installs the MLX packages it needs. A `mock` model needs nothing.
- Each upstream in `models.yaml` names a runtime (`unsloth`, `omlx`, `llama-router`, `knowline`, `glide`, `kev` or `wrap`), which knows how to start that server. `uv run systemone-gateway runtimes` lists them and their options. Another Python package can add its own; see [SPEC 3.1](docs/SPEC.md).
- A web dashboard at `/ui` shows upstream health, loaded models, logs and recent requests, and loads, checks, downloads and adds models ([Dashboard](#dashboard)).
- Design and API: [docs/SPEC.md](docs/SPEC.md). Plan and next release: [docs/ROADMAP.md](docs/ROADMAP.md); tasks are [GitHub issues](https://github.com/ushabti-io/systemone-gateway/issues).

## Quick start (Apple Silicon Mac)

```bash
uv sync
cp models.example.yaml models.yaml                      # edit: drop upstreams you don't use
hf download ggml-org/Kev-4B-GGUF Kev-4B-Q8_0.gguf       # a 4.5 GB decision GGUF for the example below
uv run python -m systemone_gateway.presets > llama-presets.ini       # GGUF decision models found on disk, for llama-server
export UNSLOTH_TOKEN=...                                # if your Unsloth server needs one
uv run systemone-gateway --config models.yaml                        # http://127.0.0.1:8700
```

```bash
curl -s localhost:8700/v1/systemone -H 'content-type: application/json' -d '{
  "model": "kev-4b-gguf",
  "state": "I was charged twice for order 1182. Please refund one of the charges.",
  "questions": {
    "team":   {"type": "choice", "instructions": "Which team should handle this?",
               "criteria": {"billing": "Charges and refunds", "shipping": "Deliveries", "returns": "Exchanges"}},
    "urgent": {"type": "noul", "instructions": "Does this need a reply today?"}
  }
}'
```

Question types are `choice`, `noul` (yes/no; the TypeSafe name) and `score`. Use `"model": "mock"` to try the API without loading anything. Logs go to `logs/` next to the config: `logs/gateway.log` has one line per request (model, status, time, error) and each upstream's lifecycle; `logs/<upstream>.log` has the output of each server the gateway launched (for example `logs/llama.log`). Watch them with `tail -f logs/*.log`. `--log-dir ""` turns file logging off.

To see which configured models actually answer, run this while the gateway is up:

```bash
uv run systemone-gateway check                    # every model, one at a time; or --model kev-4b-gguf --model glide-27b
```

It sends the example request above to each model and prints `ok`, `missing` (the upstream does not have the model, for example a GGUF not downloaded yet), `down` (upstream not running or failed to launch), or `rejected`, with the answer or the error. Models with a `launch` command are started as they are checked, so the first check of a large model can take minutes. `--json` prints one line per model; the exit status is 0 only if all are `ok`. The dashboard's Models page runs the same check with its Check and Check all buttons.

To compare models on the same questions, run `systemone-gateway bench`. It asks every model a set of labelled `choice` questions (a small bundled sample by default, or your own with `--set FILE`) and prints accuracy, calibration and latency per model; `--by-category` adds accuracy per item group and `--out` writes every answer to CSV. Results of a run on all nine models: [docs/BENCH.md](docs/BENCH.md).

### oMLX

[oMLX](https://github.com/jundot/omlx) (the macOS app) serves `POST /v1/systemone` itself, so it is configured as an upstream like the others; see `omlx` in `models.example.yaml`. Export its API key (Settings in the app) as `OMLX_API_KEY`, and use oMLX's model ids as `upstream_model` (`GET /v1/models` on port 9111; a Hugging Face cache entry is `org--name`). Two things to know:

- oMLX runs Clef, OpenJev, Decision 3.0 and LiquidAI d1 with their decision heads. It only picks up MLX checkpoints from the Hugging Face cache, so the original `Cloudflare/clef` is skipped; download an MLX conversion such as `mlx-community/clef-4bit` instead.
- Any chat model oMLX lists also answers System One requests, from the probabilities of the option letters. That works (a Qwen2.5-Coder-7B answered the example above in 0.2 s once loaded) but it is a prompted chat model, not a trained decision model. GLiDE and KnowLine show up in oMLX as plain chat models too, so they are scored that way there, not with their own inference code; keep their own servers for those.

Set `SYSTEMONE_GATEWAY_API_KEY` to require `Authorization: Bearer <key>` on `/v1/*`.

## Dashboard

The gateway serves a web dashboard at <http://127.0.0.1:8700/ui>, on the same port as the API. It is on by default
when the gateway binds to localhost. Pages:

- **Overview**: version, bind address, each upstream's health and what it has loaded right now (set `kind` on an
  upstream, as in `models.example.yaml`), the configured models with Load and Unload, which large model is
  resident, and the last 500 requests with per-model latency.
- **Models**: every configured model with Load, Unload and Check (the canned request of `systemone-gateway check`).
- **Logs**: `gateway.log` and each launched upstream's log, filtered by level, model, status or text, with Follow.
- **On disk**: the model weights in the Hugging Face cache and `~/.lmstudio/models`, the configured models that use
  them or miss them (with the `hf download` command), and Delete for a repo, after a confirmation.
- **Hugging Face**: search the Hub and show a model's card, files, license and whether it fits in memory. Set
  `HF_TOKEN` in the gateway's environment for gated repos.
- **Downloads**: download a model's files with progress, cancel, pause and resume. GGUFs go through a llama-server
  router if one is configured, everything else into the Hugging Face cache.
- **Config**: `models.yaml` with secrets redacted, an Add model form (comments kept, the previous file saved as
  `models.yaml.bak`) and a Reload button.

![Overview page: upstream health, loaded models and the one-large-model state](docs/images/overview.png)

![Models page: Load, Unload and Check per model](docs/images/models.png)

![Config page: Reload and the Add model form](docs/images/config.png)

The screenshots come from a demo config against the stub upstream in `tests/fake_upstream.py`, not real models.

**Security.** The dashboard can download files, edit `models.yaml` and stop processes, so it and its admin API at
`/admin/api` are guarded against other web pages in your own browser as well as other machines:

- It only answers requests whose `Host` is localhost (or a name in `server.allowed_hosts`), which stops DNS
  rebinding.
- Every change (POST, PUT, PATCH, DELETE) needs a CSRF token that matches a `SameSite=Strict` cookie, and an
  `Origin` header, when the browser sends one, must name an allowed host. The gateway sends no CORS headers.
- With `SYSTEMONE_GATEWAY_API_KEY` set, the dashboard asks for the key once and keeps an `HttpOnly` session cookie;
  scripts can send `Authorization: Bearer <key>` instead.
- On a bind address other than localhost it is off unless an API key is set.
- Tokens are never shown: pages name the environment variable and say whether it is set.

The full threat model is in [SPEC 3.4](docs/SPEC.md) and [SECURITY.md](SECURITY.md).

**Turning it off.** Start the gateway with `--no-dashboard`, or set `dashboard: false` under `server:` in
`models.yaml`. The `/ui` and `/admin/api` routes then answer 404; `/v1/*` and `/healthz` are unchanged.

**Reloading the config.** After editing `models.yaml`, reload it without restarting: the Reload button on the Config page,
`kill -HUP <gateway pid>`, or `curl -X POST -H "Authorization: Bearer $SYSTEMONE_GATEWAY_API_KEY" http://127.0.0.1:8700/admin/api/reload`
(with no API key set, use the dashboard or SIGHUP: the admin API then needs the CSRF token). A file that does not
validate changes nothing. Upstreams you did not change keep running ([SPEC 3.5](docs/SPEC.md)).

## Model licenses

systemone-gateway itself is Apache-2.0 (see [LICENSE](LICENSE)). The models it routes to have their own licenses, taken from each Hugging Face repo's `license` tag:

| Model (`model` name) | Hugging Face repo | License |
|---|---|---|
| kev-4b, kev-4b-mlx | [jaredpalmer/kev-4b](https://hf.co/jaredpalmer/kev-4b) | Apache-2.0 |
| kev-4b-gguf | [ggml-org/Kev-4B-GGUF](https://hf.co/ggml-org/Kev-4B-GGUF) | Apache-2.0 |
| kev-9b | [ggml-org/Kev-9B-GGUF](https://hf.co/ggml-org/Kev-9B-GGUF) | Apache-2.0 |
| clef | [Cloudflare/clef](https://hf.co/Cloudflare/clef) | Apache-2.0 |
| laya | [convaiinnovations/laya](https://hf.co/convaiinnovations/laya) | Apache-2.0 |
| laya-gguf | [ggml-org/Laya-GGUF](https://hf.co/ggml-org/Laya-GGUF) | Apache-2.0 |
| nimble-9b-v3 | [bespokelabs/Bespoke-Nimble-9B-v3](https://hf.co/bespokelabs/Bespoke-Nimble-9B-v3) | CC BY-NC 4.0 |
| knowline-12b | [sergolsub/knowline-12B-MLX-8bit](https://hf.co/sergolsub/knowline-12B-MLX-8bit) | Apache-2.0 |
| knowline-31b | [PelaAI/KnowLine-31B-Gen2](https://hf.co/PelaAI/KnowLine-31B-Gen2) | Apache-2.0 |
| clef-omlx | [mlx-community/clef-4bit](https://hf.co/mlx-community/clef-4bit) | Apache-2.0 |
| glide-27b | [netprojects/GLiDE-27B-MLX-8bit](https://hf.co/netprojects/GLiDE-27B-MLX-8bit) | Fastino Community License |

## Tests

```bash
uv run pytest
```

CI runs the same suite on Linux (Python 3.11 and 3.13) for every pull request; see [.github/workflows/tests.yml](.github/workflows/tests.yml). Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
