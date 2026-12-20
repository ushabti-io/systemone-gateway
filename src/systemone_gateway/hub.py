"""Hugging Face Hub browser for the dashboard (issue #19, SPEC 3.7): search, model card, files, license.

Every Hub call runs here, in the gateway, so no token reaches the browser. The only token used is `HF_TOKEN` from
the environment (`token=False` otherwise, so a login saved by `hf auth login` is not picked up silently). Calls are
blocking (huggingface_hub uses a sync client); async callers run them in a worker thread.

Model cards are rendered with markdown-it in CommonMark mode with raw HTML off: HTML in a card comes out as text,
and markdown-it refuses `javascript:`, `vbscript:` and `file:` links. The dashboard's CSP (`default-src 'self'`)
also keeps the page from loading images or scripts from other hosts.
"""
import os
import re

import httpx

from . import presets

FORMATS = ("gguf", "mlx", "safetensors")
MAX_CARD = 200_000                   # bytes of README read; longer cards are cut
# The memory a large model may use, as a share of unified memory. macOS lets the GPU wire about 2/3 to 3/4 of RAM
# by default (the iogpu.wired_limit_mb sysctl changes it); 0.75 is the upper end, so the estimate is optimistic.
GPU_SHARE = 0.75
OVERHEAD = 1.15                      # KV cache and runtime buffers on top of the weights, as a rough factor
# The Hub tag decision model repos carry (ggml-org/Kev-4B-GGUF, jaredpalmer/kev-4b and Cloudflare/clef all have it;
# only Clef also has `systemone`), checked 2026-12-19. `search` matches repo names only, so this is a tag filter.
DECISION_TAG = "decision-model"
# Files that come with safetensors weights. `.py` covers runtimes that load code from the snapshot (the KnowLine
# runtimes and `wrap` modules); downloading a file does not run it.
SUPPORT_EXT = (".json", ".txt", ".model", ".tiktoken", ".jinja", ".py")


class HubError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def token() -> str | bool:
    return os.environ.get("HF_TOKEN") or False


def api():
    from huggingface_hub import HfApi
    return HfApi(token=token(), library_name="systemone-gateway")


def _errors(e: Exception, repo: str = "") -> HubError:
    from huggingface_hub import errors
    if isinstance(e, errors.GatedRepoError):
        return HubError(403, f"{repo} is gated: accept its terms on huggingface.co, then set HF_TOKEN for the gateway"
                        if not token() else f"{repo} is gated and HF_TOKEN has no access: accept its terms first")
    if isinstance(e, errors.RepositoryNotFoundError):
        return HubError(404, f"{repo} not found on the Hub (or private"
                        + (" and HF_TOKEN has no access)" if token() else "; set HF_TOKEN to see private repos)"))
    if isinstance(e, (errors.HfHubHTTPError, httpx.HTTPError, OSError)):
        return HubError(502, f"the Hub could not be reached: {type(e).__name__}")
    raise e


def known_repos(cfg=None) -> list[str]:
    """Decision model repos this gateway knows: the router GGUFs in presets, and those the config refers to."""
    repos = [repo for repo, _, _ in presets.DECISION_GGUFS.values()]
    if cfg is not None:
        from .inventory import references
        repos += [r.repo for refs in references(cfg).values() for r in refs]
    return list(dict.fromkeys(repos))


def search(q: str = "", fmt: str = "", decision: bool = False, limit: int = 30) -> list[dict]:
    """Model repos by text, optionally only one weights format; `decision` searches for System One models."""
    if fmt and fmt not in FORMATS:
        raise HubError(422, f"format must be one of {', '.join(FORMATS)}")
    tags = [t for t in (fmt, DECISION_TAG if decision else "") if t]
    try:
        found = api().list_models(search=q.strip() or None, filter=tags or None, sort="downloads",
                                  limit=max(1, min(limit, 100)))
        return [_brief(m) for m in found]
    except Exception as e:                       # noqa: BLE001 (mapped or re-raised in _errors)
        raise _errors(e) from e


def _brief(m) -> dict:
    tags = list(m.tags or [])
    return {"id": m.id, "downloads": m.downloads, "likes": m.likes, "gated": bool(m.gated),
            "formats": [f for f in FORMATS if f in tags], "pipeline": m.pipeline_tag,
            "license": _license(tags, None)}


def _license(tags: list[str], card_data) -> str | None:
    lic = None
    if card_data is not None:
        lic = card_data.get("license") if hasattr(card_data, "get") else getattr(card_data, "license", None)
    if not lic:
        lic = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    return lic


def memory_bytes() -> int | None:
    """Physical memory (unified memory on Apple Silicon)."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def fit(size: int, memory: int | None) -> dict:
    """Whether weights of `size` bytes fit the one-large-model budget. An estimate, and labelled as one."""
    if not memory or not size:
        return {"estimate": True, "fits": None, "needs": None, "budget": None}
    needs, budget = int(size * OVERHEAD), int(memory * GPU_SHARE)
    return {"estimate": True, "fits": needs <= budget, "needs": needs, "budget": budget}


def weight_sets(files: list[dict]) -> list[dict]:
    """What would be downloaded to run the repo: each GGUF on its own (one quant, split parts together), or all
    safetensors together with the config and tokenizer files they need. Each set: {"name", "format", "size",
    "files", "support"}; `size` counts both lists."""
    sets: dict[str, dict] = {}
    for f in files:
        p = f["path"]
        if p.lower().endswith(".gguf"):
            name = re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", p, flags=re.I)     # split GGUF parts
            s = sets.setdefault(name, {"name": name, "format": "gguf", "size": 0, "files": []})
        elif p.lower().endswith(".safetensors"):
            s = sets.setdefault("safetensors", {"name": "all .safetensors", "format": "safetensors", "size": 0,
                                                "files": []})
        else:
            continue
        s["size"] += f["size"] or 0
        s["files"].append(p)
    # safetensors weights do not load on their own: config, tokenizer and the like come with them (a GGUF holds
    # all of that inside the file).
    if "safetensors" in sets:
        st = sets["safetensors"]
        st["support"] = [f["path"] for f in files if f["path"].lower().endswith(SUPPORT_EXT)]
        st["size"] += sum(f["size"] or 0 for f in files if f["path"] in st["support"])
    for s in sets.values():
        s.setdefault("support", [])
    return sorted(sets.values(), key=lambda s: (s["format"], s["size"]))


def check_repo(repo: str) -> None:
    """Refuse anything that is not `org/name` as the Hub client accepts it (no `--`, no leading or trailing
    punctuation, at most 96 characters), so a bad name is a 422 here and never an error from inside the client."""
    from huggingface_hub.utils import HFValidationError, validate_repo_id
    if not isinstance(repo, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise HubError(422, "repo must look like org/name")
    try:
        validate_repo_id(repo)
    except HFValidationError as e:
        raise HubError(422, f"repo must look like org/name: {e}") from e


def readme(repo: str) -> str:
    """The repo's README.md, at most MAX_CARD bytes: the body is streamed and reading stops at the limit, so a huge
    card costs neither the bandwidth nor the memory of the whole file."""
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    url = hf_hub_url(repo, "README.md")
    try:
        with httpx.stream("GET", url, headers=build_hf_headers(token=token(), library_name="systemone-gateway"),
                          follow_redirects=True, timeout=20) as r:
            if r.status_code == 404:
                return ""
            if r.status_code in (401, 403):
                raise HubError(403, f"{repo}'s card needs access: accept its terms and set HF_TOKEN")
            if r.status_code != 200:
                raise HubError(502, f"the Hub answered {r.status_code} for the model card")
            body = bytearray()
            for chunk in r.iter_bytes():
                body += chunk
                if len(body) >= MAX_CARD:
                    break
    except httpx.HTTPError as e:
        raise HubError(502, f"the Hub could not be reached: {type(e).__name__}") from e
    return bytes(body[:MAX_CARD]).decode("utf-8", errors="ignore")   # a cut multi-byte character is dropped


def render_card(text: str) -> str:
    """Model card Markdown as HTML that is safe to put in the page: front matter dropped, raw HTML escaped."""
    from markdown_it import MarkdownIt
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            text = text[end + 4:]
    return MarkdownIt("commonmark", {"html": False}).enable("table").render(text)


def model(repo: str, card: bool = True) -> dict:
    """One repo: license, gated, files with sizes, weight sets with a fit estimate, and the rendered card."""
    check_repo(repo)
    try:
        info = api().model_info(repo, files_metadata=True)
    except Exception as e:                       # noqa: BLE001
        raise _errors(e, repo) from e
    files = [{"path": s.rfilename, "size": s.size} for s in (info.siblings or [])]
    mem = memory_bytes()
    sets = [{**s, "fit": fit(s["size"], mem)} for s in weight_sets(files)]
    out = {"id": info.id, "license": _license(list(info.tags or []), info.card_data), "gated": info.gated or False,
           "private": bool(info.private), "downloads": info.downloads, "likes": info.likes,
           "formats": [f for f in FORMATS if f in (info.tags or [])], "pipeline": info.pipeline_tag,
           "sha": info.sha, "files": files, "size": sum(f["size"] or 0 for f in files), "weights": sets,
           "memory": mem, "card_html": None, "card_error": None}
    if card:
        try:
            out["card_html"] = render_card(readme(repo))
        except HubError as e:
            out["card_error"] = e.detail
    return out
