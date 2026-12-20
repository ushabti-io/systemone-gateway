"""The dashboard's config editor (issue #21, SPEC 3.9): view models.yaml and add models to it.

- Reading returns the file as written and as parsed. A value that looks like a secret is replaced by REDACTED in
  both, so no token ever leaves the gateway in a response (AGENTS.md: no secrets in files or API responses).
- Adding a model takes only the fields in ADD_FIELDS from the request. The file is never replaced with text from a
  request, so launch commands, runtimes and upstreams still come only from the file as its owner wrote it.
- Checking runs the same validation as loading the file (pydantic `Config`, then `config.validate` and
  `backends.check`), and refuses any value that looks like a secret: tokens belong in the environment variable that
  `token_env` names.
- Saving writes a temporary file next to the real one and renames it over the original, so a reader sees the old
  file or the new one and never half of it. The previous file is kept as `models.yaml.bak`.
- Adding a model edits the file with ruamel.yaml in round-trip mode, which keeps comments, key order and quoting.
"""
import hashlib
import io
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import yaml

# A plain YAML scalar anywhere (no ": ", "," or "#"), so redacted text still parses.
REDACTED = "REDACTED-use-an-environment-variable"

# Values that look like a credential, whatever key holds them.
SECRET_VALUES = re.compile(
    r"hf_[A-Za-z0-9]{30,}"                      # Hugging Face
    r"|sk-[A-Za-z0-9_-]{20,}"                   # OpenAI-style API keys
    r"|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"            # Slack
    r"|AKIA[0-9A-Z]{16}"                        # AWS access key id
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?i:bearer)\s+[A-Za-z0-9._~+/=-]{16,}")
# Keys whose string value is a secret (HF_TOKEN, api_key, password ...). `*_env` keys name a variable instead.
SECRET_KEYS = re.compile(r"(?i)(^|[_.-])(token|secret|password|passwd|api[_-]?key|access[_-]?key)($|[_.-])")
# Command-line flags whose next argument is a secret (`--api-key abc`), and the `--flag=value` form.
SECRET_FLAGS = re.compile(r"(?i)^--?(api[-_]?key|token|password|secret|hf[-_]token)(=.+)?$")

# Model names: what clients send in `model`; may hold "/" and ":" (`org/name:TAG`).
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}")
MAX_RAW = 1_000_000
# The only fields a request may set. Upstreams, launch commands and runtimes are not among them: what the gateway
# runs comes only from the file as its owner wrote it (AGENTS.md, SECURITY.md).
ADD_FIELDS = ("backend", "upstream", "upstream_model", "large", "license", "description")


class EditError(Exception):
    """Refused; the file is unchanged. `status` is the HTTP status to answer with."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def _scalar(v: Any) -> bool:
    """A value that can hold a secret: a non-empty string, or a number (`password: 123456` parses as an int)."""
    if isinstance(v, bool):
        return False
    return (isinstance(v, str) and bool(v.strip())) or isinstance(v, (int, float))


def _secret_key(key: Any) -> bool:
    return isinstance(key, str) and not key.lower().endswith("_env") and bool(SECRET_KEYS.search(key))


def secrets(data: Any, path: str = "") -> list[str]:
    """Where `data` (parsed YAML) holds a value that looks like a secret, as dotted paths. Never the values."""
    found: list[str] = []
    if isinstance(data, dict):
        for k, v in data.items():
            p = f"{path}.{k}" if path else str(k)
            if _secret_key(k) and _scalar(v):
                found.append(p)
            else:
                found += secrets(v, p)
    elif isinstance(data, list):
        for i, v in enumerate(data):
            p = f"{path}[{i}]"
            prev = data[i - 1] if i else None
            if (_scalar(v) and isinstance(prev, str) and SECRET_FLAGS.match(prev) and "=" not in prev) or (
                    isinstance(v, str) and SECRET_FLAGS.match(v) and "=" in v):
                found.append(p)
            else:
                found += secrets(v, p)
    elif isinstance(data, str) and SECRET_VALUES.search(data):
        found.append(path or "(top)")
    return found


def _secret_values(data: Any) -> list[str]:
    """The secret-looking strings themselves, for redaction only."""
    out: list[str] = []
    if isinstance(data, dict):
        for k, v in data.items():
            out += [str(v)] if _secret_key(k) and _scalar(v) else _secret_values(v)
    elif isinstance(data, list):
        for i, v in enumerate(data):
            prev = data[i - 1] if i else None
            if _scalar(v) and isinstance(prev, str) and SECRET_FLAGS.match(prev) and "=" not in prev:
                out.append(str(v))
            elif isinstance(v, str) and SECRET_FLAGS.match(v) and "=" in v:
                out.append(v.split("=", 1)[1])
            else:
                out += _secret_values(v)
    elif isinstance(data, str):
        out += [m.group(0) for m in SECRET_VALUES.finditer(data)]
    return out


# In the source text, comments included: `KEY: value` under a secret key, and `--api-key value` / `--token=value`.
_KEY_LINE = re.compile(r"(?m)^(?P<lead>[ \t]*(?:#[ \t#]*)?(?:-[ \t]+)?)(?P<key>[\w.-]+)(?P<sep>[ \t]*:[ \t]*)"
                       r"(?P<value>[^\s#{}\[\]][^\n]*?)[ \t]*(?P<rest>(?:[ \t]#.*)?)$")
_FLAG_VALUE = re.compile(r"(?i)(?P<flag>--?(?:api[-_]?key|token|password|secret|hf[-_]token))(?P<sep>[ \t]*[=,][ \t]*|[ \t]+)"
                         r"(?P<value>[^\s,\]\}'\"#]+)")


def _redact_text(raw: str) -> str:
    """Secret-looking spans in the text itself, comments included (a commented-out `HF_TOKEN: ...` still leaks)."""
    raw = SECRET_VALUES.sub(REDACTED, raw)

    def key_line(m):
        if not _secret_key(m["key"]) or m["value"] in (REDACTED, "", "|", ">", "|-", ">-"):
            return m.group(0)
        return f"{m['lead']}{m['key']}{m['sep']}{REDACTED}{(' ' + m['rest'].strip()) if m['rest'] else ''}"
    raw = _KEY_LINE.sub(key_line, raw)
    return _FLAG_VALUE.sub(lambda m: f"{m['flag']}{m['sep']}{REDACTED}", raw)


# Shorter values are not replaced as substrings of the text (`password: 1` would hit every "1" in the file); the
# line and flag patterns redact them where they stand, and the round-trip check withholds the text if one is left.
MIN_REPLACE = 8


def _redact_data(x: Any) -> Any:
    """A copy of parsed YAML with each secret replaced where it stands (the same places `secrets` reports)."""
    if isinstance(x, dict):
        return {k: REDACTED if _secret_key(k) and _scalar(v) else _redact_data(v)
                for k, v in x.items()}
    if isinstance(x, list):
        out = []
        for i, v in enumerate(x):
            prev = x[i - 1] if i else None
            if _scalar(v) and isinstance(prev, str) and SECRET_FLAGS.match(prev) and "=" not in prev:
                out.append(REDACTED)
            elif isinstance(v, str) and SECRET_FLAGS.match(v) and "=" in v:
                out.append(v.split("=", 1)[0] + "=" + REDACTED)
            else:
                out.append(_redact_data(v))
        return out
    if isinstance(x, str):
        return SECRET_VALUES.sub(REDACTED, x)
    return x


def redact(raw: str, data: Any) -> tuple[str, Any]:
    """`raw` and `data` with every secret-looking value replaced by REDACTED."""
    for v in sorted({v for v in _secret_values(data) if len(v.strip()) >= MIN_REPLACE}, key=len, reverse=True):
        raw = raw.replace(v, REDACTED)
    return _redact_text(raw), _redact_data(data)


def digest(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def _path(app) -> Path:
    path = app.state.config_path
    if path is None:
        raise EditError(409, "this gateway was not started from a config file, so there is no file to edit")
    return Path(path).resolve()          # a symlinked models.yaml: edit the file it points to, keep the link


def _read(path: Path, missing_ok: bool = False) -> str | None:
    """The file's text (UTF-8, at most MAX_RAW bytes), as an EditError when it cannot be read."""
    try:
        if path.stat().st_size > MAX_RAW:
            raise EditError(413, f"{path.name} is over {MAX_RAW} bytes; edit it in an editor")
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as e:
        if missing_ok:
            return None
        raise EditError(404, f"{path.name}: not found") from e
    except UnicodeDecodeError as e:
        raise EditError(422, f"{path.name} is not UTF-8 text") from e
    except OSError as e:
        raise EditError(404, f"{path.name}: {e.strerror or type(e).__name__}") from e


def read(app) -> dict:
    """The config file as written and as parsed, secrets redacted. `sha` is what a save must name as `base`."""
    path = _path(app)
    raw = _read(path)
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        # Without a parse there is no telling which values are secrets, so show none of the file (fail closed).
        return {"path": str(path), "raw": None, "parsed": None, "sha": digest(raw), "error": yaml_error(e),
                "secrets": [], "redacted": True}
    shown, parsed = redact(raw, data)
    if not _redaction_holds(shown, parsed):
        shown = None                      # a secret written with YAML quoting or folding: show no raw text
    return {"path": str(path), "raw": shown, "parsed": parsed, "sha": digest(raw), "error": None,
            "secrets": secrets(data), "redacted": shown != raw}


def _redaction_holds(shown: str, parsed) -> bool:
    """True when the redacted text parses to exactly the redacted data. Redaction replaces decoded values in the
    source, which misses a secret whose source differs from its value (`'can''t'`, folded or escaped strings);
    such a secret would still parse out of `shown`, so the text is then withheld (fail closed)."""
    try:
        return yaml.safe_load(shown) == parsed
    except yaml.YAMLError:
        return False


def yaml_error(e: Exception) -> str:
    """Where and what a YAML error is, without the source lines PyYAML and ruamel quote (they may hold secrets)."""
    mark = getattr(e, "problem_mark", None)
    where = f"line {mark.line + 1}, column {mark.column + 1}: " if mark is not None else ""
    return where + str(getattr(e, "problem", None) or type(e).__name__)


def check(raw: str):
    """Validate `raw` as models.yaml. Returns the Config; raises EditError(422) with the reason."""
    from . import backends
    from .config import Config, validate
    if len(raw) > MAX_RAW:
        raise EditError(413, f"the text is over {MAX_RAW} bytes")
    if REDACTED in raw:
        raise EditError(422, "the text still holds a redacted value; remove that secret from the file in an editor "
                             "and name its environment variable with token_env")
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        raise EditError(422, f"not valid YAML: {yaml_error(e)}") from e
    if where := secrets(data):
        raise EditError(422, "refusing to save what looks like a secret at " + ", ".join(where[:10])
                        + "; put it in an environment variable and name that variable with token_env")
    try:
        cfg = Config.model_validate(data)
        validate(cfg)
        backends.check(cfg)
    except (ValueError, TypeError, OSError) as e:      # pydantic's ValidationError is a ValueError
        raise EditError(422, f"{type(e).__name__}: {e}"[:2000]) from e
    return cfg


def save(app, raw: str, base: str | None) -> dict:
    """Check `raw`, then replace the file with it, keeping the old one as `<name>.bak`. `base` is the `sha` the
    caller read; a file changed since then is not overwritten (409)."""
    cfg = check(raw)
    path = _path(app)
    old = _read(path, missing_ok=True)
    if old is not None and base is not None and digest(old) != base:
        raise EditError(409, f"{path.name} changed since it was read; load it again and redo the change")
    if old is not None and digest(old) == digest(raw):
        return {"path": str(path), "backup": None, "changed": False, "sha": digest(raw), "cfg": cfg}
    try:
        mode = path.stat().st_mode & 0o777 if old is not None else 0o644
    except OSError:
        mode = 0o644
    backup = path.with_name(path.name + ".bak")
    if old is not None:
        _write(backup, old, mode)
    # Last look before the rename: an editor may have saved since `old` was read. This narrows the window to the
    # rename itself; it cannot close it, since an editor takes no lock the gateway could share.
    if _read(path, missing_ok=True) != old:
        raise EditError(409, f"{path.name} changed while saving; load it again and redo the change")
    _write(path, raw, mode)
    return {"path": str(path), "backup": str(backup) if old is not None else None, "changed": True,
            "sha": digest(raw), "cfg": cfg}


def _write(path: Path, text: str, mode: int) -> None:
    """Write `text` to `path` atomically: a new temp file (mkstemp: O_EXCL, an unpredictable name, so nothing can
    be planted there), fsync, rename over `path`, then fsync the folder so the rename survives a crash."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            os.fchmod(f.fileno(), mode)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        try:
            dfd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(dfd)
        except OSError:
            pass
        finally:
            os.close(dfd)
    finally:
        if tmp.exists():
            tmp.unlink()


def add_model(raw: str, name: str, fields: dict) -> str:
    """`raw` with a model added under `models`, comments and layout kept. Raises EditError."""
    from ruamel.yaml import YAML
    from ruamel.yaml.comments import CommentedMap
    if not isinstance(name, str) or not MODEL_NAME.fullmatch(name):
        raise EditError(422, "name: letters, digits and . _ : / @ + -, starting with a letter or digit")
    entry = CommentedMap()
    for k in ADD_FIELDS:
        v = fields.get(k)
        if k == "large":
            if v not in (None, False, True):
                raise EditError(422, "large must be true or false")
            if v:
                entry[k] = True
            continue
        if v is None or v == "":
            continue
        if not isinstance(v, str) or "\n" in v or len(v) > 500:
            raise EditError(422, f"{k} must be one line of text")
        entry[k] = v.strip()
    if "backend" not in entry:
        raise EditError(422, "backend is required (systemone_http for a model an upstream serves)")
    rt = YAML()
    rt.preserve_quotes = True
    rt.width = 4096                       # never re-wrap long lines of the existing file
    try:
        data = rt.load(raw)
    except Exception as e:                # ruamel's own error types
        raise EditError(422, f"the file is not valid YAML, so a model cannot be added: {yaml_error(e)}") from e
    if not isinstance(data, dict):
        raise EditError(422, "the file is not a mapping with `models`")
    models = data.get("models")
    if models is None:
        models = data["models"] = CommentedMap()
    if not isinstance(models, dict):
        raise EditError(422, "`models` is not a mapping")
    if name in models:
        raise EditError(409, f"model {name!r} is already in the file")
    models[name] = entry
    out = io.StringIO()
    try:
        rt.dump(data, out)
    except Exception as e:                # ruamel cannot re-emit some documents
        raise EditError(422, f"this file cannot be edited here ({type(e).__name__}); add the model in an editor") from e
    return out.getvalue()


def suggest(cfg, repo: str = "", files: list[str] | None = None, via: str = "", upstream: str = "") -> dict:
    """Prefill for the Add model form from a repo and files on disk or just downloaded (SPEC 3.9)."""
    from .downloads import router_tag
    files = files or []
    base = repo.rsplit("/", 1)[-1].lower() if repo else ""
    out = {"name": base, "backend": "systemone_http", "upstream": "", "upstream_model": "", "large": False,
           "license": "", "description": f"{repo} from the dashboard" if repo else ""}
    tag = next((t for t in (router_tag(f) for f in files if f.lower().endswith(".gguf")) if t), None)
    routers = [k for k, u in cfg.upstreams.items() if u.kind == "llama-router"]
    if upstream in routers:                          # the router a download went through comes first
        routers.remove(upstream)
        routers.insert(0, upstream)
    if tag:                               # only a router download is known to be listed under `org/name:TAG`
        stem = re.sub(r"(?i)-gguf$", "", base)
        out["name"] = f"{stem}-{tag.lower()}"
        if routers and via == "router":
            # llama-server's router lists a model it downloaded as `org/name:TAG` (seen with 1.2.0).
            out.update(upstream=routers[0], upstream_model=f"{repo}:{tag}")
    if out["name"] in cfg.models:
        out["name"] += "-2"
    return out


def preset_hint(cfg, name: str) -> str | None:
    """What to do about llama-server's preset when a model on a router upstream was added, or None."""
    m = cfg.models.get(name)
    u = cfg.upstreams.get(m.upstream) if m and m.upstream else None
    if u is None or u.kind != "llama-router":
        return None
    um = m.upstream_model or name
    if re.fullmatch(r"[^/\s]+/[^/\s:]+:[A-Za-z0-9_.-]+", um):
        return (f"{um} is the name llama-server's router lists a GGUF under once it has downloaded it (seen with "
                "llama-server 1.2.0), so no preset entry is needed for a router download. If the router does not "
                "list it, add a section for it to its --models-preset file.")
    return (f"If the router runs with --models-preset, its preset needs a [{um}] section naming the GGUF file; "
            "python -m systemone_gateway.presets writes one for the decision GGUFs it knows.")


async def apply(app, raw: str, base: str | None, added: str | None = None, reload: bool = True) -> dict:
    """Save `raw` (one save at a time), then reload it so the change takes effect without a restart (SPEC 3.5)."""
    import asyncio
    from .reload import ReloadError
    from .reload import reload as do_reload
    lock = app.state.__dict__.setdefault("config_write_lock", asyncio.Lock())
    async with lock:
        out = await asyncio.to_thread(save, app, raw, base)
        cfg = out.pop("cfg")
        if added:
            out["added"] = added
            out["preset"] = preset_hint(cfg, added)
        if reload and out["changed"]:
            try:
                out["reload"] = await do_reload(app)
            except ReloadError as e:
                out["reload_error"] = e.detail
    return out


async def add(app, data: dict) -> dict:
    import asyncio
    name = data.get("name")
    if extra := sorted(set(data) - set(ADD_FIELDS) - {"name", "base", "reload"}):
        raise EditError(422, f"not settable here: {', '.join(map(str, extra))}; edit models.yaml for those")
    if isinstance(data.get("large"), str):            # a form's checkbox
        data = {**data, "large": data["large"].lower() in ("on", "true", "1", "yes")}
    current = await asyncio.to_thread(_read, _path(app))
    base = data.get("base")
    if base is not None and digest(current) != base:
        raise EditError(409, "the config file changed since it was read; load it again and redo the change")
    raw = await asyncio.to_thread(add_model, current, name, data)
    return await apply(app, raw, digest(current), added=name, reload=data.get("reload", True) is not False)
