# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue or pull request.

1. Use GitHub private vulnerability reporting:
   [open a draft security advisory](https://github.com/ushabti-io/systemone-gateway/security/advisories/new), or go
   to the repository's **Security** tab and choose **Report a vulnerability**.
2. If you cannot use GitHub for this, open a public issue that only asks for a private contact, with no details of
   the problem.

Include the version (`pip show systemone-gateway` or the commit), how you run it (bind address, whether
`SYSTEMONE_GATEWAY_API_KEY` is set, which upstreams), the steps to reproduce, and what an attacker gains.

This is a small project maintained in spare time. Expect an acknowledgement within a week. A fix is released as a
new patch version, and the advisory is published once the fix is out.

## Supported versions

Only the latest release on PyPI and the `main` branch get security fixes.

## Threat model

systemone-gateway is a **single-user, local** service. It is meant to run on one machine and be called by apps on
that machine. It is not designed to be exposed to the internet or to untrusted networks.

### What is trusted

- **The operator and the local config.** `models.yaml` and the command line are trusted input. An upstream's
  `launch.command` is run as a process of the gateway's user, and `systemone_gateway.wrap --module` imports and
  runs the named Python file. Treat both like a shell script: only point them at code you trust, including
  inference scripts shipped inside model repositories. The `knowline` and `wrap` runtimes run such scripts from the
  Hugging Face cache. Pin the revision you reviewed with `@<commit>` on `model`, as `models.example.yaml` does;
  without it, a later `hf download` can change the code that runs.
- **Installed runtime plugins.** A package with a `systemone_gateway.runtimes` entry point is imported into the
  gateway's process when `models.yaml` names its runtime (or when you run `systemone-gateway runtimes`). A request
  can never name a runtime.
- **Upstream servers you configure.** The gateway forwards requests to them and checks the shape of their answers,
  but it does not defend against a malicious upstream.

### What is not trusted

- **Request bodies** sent to `/v1/systemone`. They are validated against the System One schema (docs/SPEC.md) and
  can only select models that are in the config. A request can never choose a command to run, a file to read, or
  an upstream URL.
- **Web pages in the user's browser.** Any page can send requests to `localhost`, and DNS rebinding can make a
  remote site appear to be on `127.0.0.1`. Binding to loopback alone does not stop either.
- **Other users and machines on the network**, if the gateway is bound to a non-loopback address.

### Protections

- **Loopback bind by default.** The gateway listens on `127.0.0.1:8700` and `wrap` on `127.0.0.1`. Binding to
  another address is an explicit choice (`--host` or `server.host`); if you do, set `SYSTEMONE_GATEWAY_API_KEY`.
- **Optional API key.** With `SYSTEMONE_GATEWAY_API_KEY` set, every `/v1/*` request needs
  `Authorization: Bearer <key>`, compared in constant time. `/healthz` stays open and reveals nothing but liveness.
- **No secrets in files.** Upstream tokens are read from environment variables whose *names* are given by
  `token_env` in the config; the config never holds the token itself. `models.yaml`, `.env*` and `logs/` are
  git-ignored. Do not commit them, and do not paste tokens into issues or logs you share.
- **Logs.** `logs/gateway.log` records one line per request (method, path, status, time, model, request id, error)
  and upstream lifecycle events. It does not record request bodies or tokens, but an error message (cut to 500
  characters) can quote part of a rejected request. Upstream logs (`logs/<upstream>.log`) hold whatever those
  servers print. Review logs before sharing them.

### Dashboard and admin API (0.2.0)

The dashboard at `/ui` and its admin API at `/admin/api/*` change config, download and delete models and stop
processes, so they are held to stricter rules (docs/SPEC.md 3.4). The guard is in `src/systemone_gateway/admin.py` (#12) and
covers every route under those paths; the first four rules below are enforced and tested in `tests/test_admin.py`:

- **Host allow-list:** requests whose `Host` is not a loopback name, the bind host, or a configured allowed host
  are refused. This blocks DNS rebinding.
- **Origin and CSRF:** every state-changing request (POST, PUT, PATCH, DELETE) needs a CSRF token that matches the
  `sog_csrf` cookie, and an `Origin` header, when the client sends one, must name an allowed host. Requests that
  carry the API key as a Bearer header skip the token check, because browsers never attach that header on their
  own. No CORS headers are sent. This covers `/ui` too: without a session (key set) a `/ui` GET shows the login
  form, but a `/ui` POST is refused with 401 before it reaches a handler.
- **Process actions (#15):** load, unload, start and stop act only on models and upstreams named in the config; the
  request names a target, never a command. Commands still come only from `launch` blocks in the local config.
- **Off on non-loopback binds** unless `SYSTEMONE_GATEWAY_API_KEY` is set; when it is set, admin calls need the key
  or a session from logging in with it.
- **No secrets in responses:** the admin API may report which `token_env` variables are set, never their values.
- **Request bodies stay out by default:** the recent-requests buffer (#17) keeps time, model, status, latency, id
  and error only. `server.keep_request_bodies: true` adds bodies, in memory only, readable through the admin API.
- **Confined file access:** log reads (#16) only open files listed in `log_dir` (regular files named `*.log` or
  `*.log.N`, no symlinks, opened with `O_NOFOLLOW`); any other name is a 404. Cache deletes (#18, tested in
  `tests/test_inventory.py`) remove only a repo folder the scan found at its place under a scanned cache root,
  with no symlink or `..` on the way.
- **Hub access (#19, #20), tested in `tests/test_hub.py` and `tests/test_downloads.py`:** every Hub call runs in the
  gateway, so no token reaches the browser, and the only token used is `HF_TOKEN` from the environment. Repo ids are
  validated, a download may only fetch files listed in the repo's file list, and model cards are rendered with raw
  HTML off.
- **Config editor (#21), tested in `tests/test_configedit.py`:** the dashboard can add a model to `models.yaml`, but a request sets only a model's
  `backend`, `upstream`, `upstream_model`, `large`, `license` and `description`; any other field is refused, and the
  file is never replaced by text from a request. Upstreams, `launch` commands and runtimes still come only from the
  file as its owner wrote it. Values that look like a secret are refused when saving and redacted when the file is
  shown. The write is atomic and the previous file is kept as `models.yaml.bak`.

### Out of scope

- Attacks that need the operator's own account, config file or shell (they can already run any command).
- Running the gateway on a public interface without an API key, or behind a proxy that rewrites `Host` and
  `Origin` to look local.
- Vulnerabilities in the upstream servers or models themselves (llama.cpp, Unsloth Studio, MLX, model weights or
  their inference code). Report those to their projects; tell us too if the gateway makes them worse.
- Denial of service by a local caller, for example by asking for large models in turn. The gateway is not a
  multi-tenant service.
