"""systemone-gateway check: send one canned System One request to each model of a running gateway and report the result.

usage: systemone-gateway check [--url http://127.0.0.1:8700] [--model NAME ...] [--skip NAME ...] [--timeout S] [--json]

Models are checked one at a time, so a launch-on-first-request upstream loads one model at a time.
Each result is one of:
  ok        200 with an answer of the right type for every question
  missing   503 because the upstream does not have the model (for example a GGUF not on disk)
  down      503 for any other reason (upstream not running, failed to launch, connection error)
  rejected  4xx/5xx other than 503 (the model refused the canned request, or is not a decision model)
  error     the gateway itself could not be reached, or answered with something unexpected
The exit status is 0 only if every checked model is ok. --json prints one object per model instead of a table.
The API key, if the gateway needs one, is read from SYSTEMONE_GATEWAY_API_KEY.
"""
import argparse
import json
import os
import sys
import time

import httpx

CANNED = {
    "state": "I was charged twice for order 1182. Please refund one of the charges.",
    "questions": {
        "team": {"type": "choice", "instructions": "Which team should handle this?",
                 "criteria": {"billing": "Charges and refunds", "shipping": "Deliveries", "returns": "Exchanges"}},
        "urgent": {"type": "noul", "instructions": "Does this need a reply today?"},
    },
}
TIMEOUT = 1800                           # seconds per model, including a launch on first request
EXPECTED = {"team": "billing"}           # a sanity hint only; a different choice is reported, not failed


def _detail(r: httpx.Response) -> str:
    try:
        d = r.json().get("detail", r.text)
    except (ValueError, AttributeError):
        d = r.text
    return d if isinstance(d, str) else json.dumps(d)


def classify(status: int, body: dict | None, detail: str) -> str:
    if status == 200:
        answers = (body or {}).get("answers") or {}
        ok = all(isinstance(answers.get(q), dict) and answers[q].get("type") == spec["type"]
                 for q, spec in CANNED["questions"].items())
        return "ok" if ok else "error"
    if status == 503:
        low = detail.lower()
        return "missing" if ("has no model" in low or "not found" in low) else "down"
    return "rejected"


def check_one(client: httpx.Client, name: str, expect: bool = True) -> dict:
    started = time.perf_counter()
    try:
        r = client.post("/v1/systemone", json={**CANNED, "model": name})
    except httpx.HTTPError as e:
        return failed(name, e, started)
    return result(name, r, started, expect)


async def check_one_async(client: httpx.AsyncClient, name: str, expect: bool = True) -> dict:
    """check_one for async callers; the dashboard runs it against the gateway's own app (admin.py)."""
    started = time.perf_counter()
    try:
        r = await client.post("/v1/systemone", json={**CANNED, "model": name})
    except httpx.HTTPError as e:
        return failed(name, e, started)
    return result(name, r, started, expect)


def failed(name: str, e: Exception, started: float) -> dict:
    """The result when the gateway could not be reached at all."""
    return {"model": name, "result": "error", "seconds": round(time.perf_counter() - started, 2),
            "detail": f"{type(e).__name__}: {e}"}


def result(name: str, r: httpx.Response, started: float, expect: bool = True) -> dict:
    """One model's result from the gateway's answer to the canned request. `expect` false skips the team hint."""
    secs = round(time.perf_counter() - started, 2)
    body = None
    if r.status_code == 200:
        try:
            body = r.json()
        except ValueError:
            return {"model": name, "result": "error", "status": 200, "seconds": secs, "detail": "response is not JSON"}
    detail = "" if r.status_code == 200 else _detail(r)
    out = {"model": name, "result": classify(r.status_code, body, detail), "status": r.status_code, "seconds": secs}
    if body is not None:
        a = body.get("answers", {})
        team, urgent = a.get("team", {}), a.get("urgent", {})
        out["answer"] = {"team": team.get("choice"), "confidence": team.get("confidence"), "urgent": urgent.get("noul")}
        if expect and out["result"] == "ok" and team.get("choice") != EXPECTED["team"]:
            out["note"] = f"team={team.get('choice')!r}, expected {EXPECTED['team']!r}"
        elif out["result"] == "error":
            out["detail"] = "answers missing or of the wrong type"
    else:
        out["detail"] = detail[:300]
    return out


RESULTS = ("ok", "missing", "down", "rejected", "error")


def counts(results: list[dict]) -> dict:
    return {k: sum(r["result"] == k for r in results) for k in RESULTS}


def _fmt(x) -> str:
    return f"{x:.2f}" if isinstance(x, float) else ("-" if x is None else str(x))


def table(results: list[dict]) -> str:
    rows = [("model", "result", "secs", "answer / detail")]
    for r in results:
        if "answer" in r:
            a = r["answer"]
            info = f"team={a['team']} conf={_fmt(a['confidence'])} urgent={_fmt(a['urgent'])}"
            if r.get("note"):
                info += f"  ({r['note']})"
        else:
            info = r.get("detail", "")
        rows.append((r["model"], r["result"], _fmt(r["seconds"]), info))
    w = [max(len(row[i]) for row in rows) for i in range(3)]
    return "\n".join(f"{a:<{w[0]}}  {b:<{w[1]}}  {c:>{w[2]}}  {d}".rstrip() for a, b, c, d in rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="systemone-gateway check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default=os.environ.get("SYSTEMONE_GATEWAY_URL", "http://127.0.0.1:8700"))
    ap.add_argument("--model", action="append", help="check only this model (repeatable); default: all")
    ap.add_argument("--skip", action="append", default=[], help="do not check this model (repeatable)")
    ap.add_argument("--timeout", type=float, default=TIMEOUT, help="seconds per model, including launch (default 1800)")
    ap.add_argument("--json", action="store_true", help="print JSON lines instead of a table")
    a = ap.parse_args(argv)

    headers = {"authorization": f"Bearer {k}"} if (k := os.environ.get("SYSTEMONE_GATEWAY_API_KEY")) else {}
    with httpx.Client(base_url=a.url, headers=headers, timeout=a.timeout) as client:
        try:
            r = client.get("/v1/models", timeout=10)
            r.raise_for_status()
            listed = r.json()["models"]
            configured = [m["name"] for m in listed]
            fake = {m["name"] for m in listed if m.get("backend") == "mock"}
        except (httpx.HTTPError, ValueError, KeyError) as e:
            print(f"systemone-gateway check: cannot list models at {a.url}/v1/models: {e}", file=sys.stderr)
            return 2
        unknown = [m for m in (a.model or []) if m not in configured]
        if unknown:
            print(f"systemone-gateway check: not configured: {', '.join(unknown)}; configured: {', '.join(configured)}",
                  file=sys.stderr)
            return 2
        names = [m for m in (a.model or configured) if m not in a.skip]
        results = []
        for name in names:
            res = check_one(client, name, expect=name not in fake)   # mock answers are arbitrary
            results.append(res)
            if a.json:
                print(json.dumps(res), flush=True)
            else:
                print(f"  {name}: {res['result']} ({res['seconds']}s)", file=sys.stderr, flush=True)
    if not a.json:
        print(table(results))
        print("\n" + ", ".join(f"{v} {k}" for k, v in counts(results).items() if v))
    return 0 if results and all(r["result"] == "ok" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
