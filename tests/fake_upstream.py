"""A tiny System One server (stdlib only) that stands in for kev.serve in tests.

usage: python fake_upstream.py PORT [--slow-start SECONDS]
Answers every choice with its first option, every noul with 0.7, every score with level 0.
A request whose state is "reject me" gets a 422, like kev's input gate. States "late400" and "late500" and model
"lategone" get oMLX's late-failure shape (HTTP 200 with an OpenAI error body); state "too long" gets oMLX's 413.
A state "sleep:N" waits N seconds before answering. POST /models/unload records the model (llama-server router
shape); GET /unloaded lists what was unloaded. POST /models/load
records loads (400 if already loaded), GET /loaded lists them. GET /health, /models (llama-server router),
/api/settings/systemone (Unsloth Studio) and /v1/models/status (oMLX, needs "Bearer omlx-key") report loaded models.
POST /models, DELETE /models?model= and POST /models/unload also act on router downloads (see DOWNLOADS).
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


UNLOADED: list[str] = []
LOADED: list[str] = []
# llama-server router downloads: model -> {"polls": GET /models seen, "state": downloading|incomplete|done}.
# POST /models starts one; it is "downloading" for 3 lists of GET /models, then cached ("unloaded"). As in
# llama-server 1.2.0, GET /models gives no byte counts; GET /models/sse sends them as download_progress events. A model whose
# name has "fail" is dropped after one list (a failed download); "slow" never finishes.
DOWNLOADS: dict[str, dict] = {}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self._send(200, {"models": [{"name": "kev-latest"}]})
        elif self.path == "/health":
            self._send(200, {"status": "ok"})
        elif self.path == "/models":                          # llama-server router
            self._send(200, {"data": [{"id": "kev-latest", "status": {"value": "loaded"}},
                                      {"id": "big-one", "status": {"value": "loading"}},
                                      {"id": "idle", "status": {"value": "unloaded"}}] + _downloads()})
        elif self.path == "/api/settings/systemone":          # Unsloth Studio
            self._send(200, {"enabled": True, "model": "kev-latest", "loaded_model": "kev-latest",
                             "loaded_backend": "mlx", "loaded_device": "mps", "loading_model": None, "error": None})
        elif self.path == "/v1/models/status":                # oMLX
            if self.headers.get("authorization") != "Bearer omlx-key":
                return self._send(401, {"detail": "API key required"})
            self._send(200, {"models": [{"id": "kev-latest", "loaded": True, "is_loading": False, "pinned": True},
                                        {"id": "cold", "loaded": False, "is_loading": False}]})
        elif self.path == "/models/sse":                      # llama-server router events (1.2.0 shape)
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            try:
                while True:
                    for model, d in list(DOWNLOADS.items()):
                        if d["state"] == "downloading":
                            ev = {"model": model, "event": "download_progress", "data": {"progress": {
                                f"https://huggingface.co/{model}.gguf": {"done": min(d["polls"], 3) * 100,
                                                                         "total": 400}}}}
                            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                return
        elif self.path == "/unloaded":
            self._send(200, {"unloaded": UNLOADED})
        elif self.path == "/loaded":
            self._send(200, {"loaded": LOADED})
        else:
            self._send(404, {"detail": "not found"})

    def do_DELETE(self):
        from urllib.parse import parse_qs, urlsplit
        parts = urlsplit(self.path)
        model = (parse_qs(parts.query).get("model") or [""])[0]
        if parts.path == "/models" and model in DOWNLOADS:
            del DOWNLOADS[model]
            return self._send(200, {"success": True})
        self._send(404, {"error": {"code": 404, "message": "model not found"}})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path.startswith("/v1/models/") and self.path.endswith("/unload"):   # oMLX: model in the path
            from urllib.parse import unquote
            model = unquote(self.path[len("/v1/models/"):-len("/unload")])
            if model == "gone-already":
                return self._send(400, {"error": {"message": f"Model not loaded: {model}",
                                                  "type": "invalid_request_error"}})
            UNLOADED.append(model)
            return self._send(200, {"status": "ok"})
        if self.path == "/models/load":                       # llama-server router
            if req["model"] in LOADED:
                return self._send(400, {"error": {"code": 400, "message": "model is already loaded"}})
            LOADED.append(req["model"])
            return self._send(200, {"success": True})
        if self.path == "/models":                            # llama-server router: start a download
            if "bad" in req.get("model", ""):
                return self._send(400, {"error": {"code": 400, "message": "model validation failed, unable to "
                                                  "download", "type": "invalid_request_error"}})
            DOWNLOADS[req["model"]] = {"polls": 0, "state": "downloading"}
            return self._send(200, {"success": True})
        if self.path.startswith("/models/unload") and req.get("model") in DOWNLOADS:
            DOWNLOADS[req["model"]]["state"] = "incomplete"   # paused: partial files kept
            return self._send(200, {"success": True})
        if self.path.startswith("/models/unload"):
            UNLOADED.append(req["model"])
            return self._send(200, {"success": True})
        if isinstance(req.get("state"), str) and req["state"].startswith("sleep:"):
            time.sleep(float(req["state"].split(":", 1)[1]))
        if req.get("state") == "busy":                        # Unsloth Studio with a chat model resident
            return self._send(409, {"detail": {"error_type": "gpu_busy", "message":
                                               "Unload the resident chat, image or video model before serving."}})
        if req.get("state") == "reject me":
            return self._send(422, {"detail": "state refused by upstream"})
        if req.get("state") == "bad400":                      # llama-server's shape for invalid input
            return self._send(400, {"error": {"code": 400, "message": "bad request", "type": "invalid_request_error"}})
        if req.get("model") == "absent":                      # llama-server router, model not in its list
            return self._send(400, {"error": {"code": 400, "message": "model 'absent' not found", "type": "invalid_request_error"}})
        if req.get("state") == "late400":                     # oMLX: a failure after its 2 s grace period
            return self._send(200, {"error": {"message": "questions are bad", "type": "invalid_request_error",
                                              "param": None, "code": None}})
        if req.get("state") == "late500":
            return self._send(200, {"error": {"message": "prefill needs more memory", "type": "server_error",
                                              "param": None, "code": None}})
        if req.get("state") == "too long":                   # oMLX: state does not fit the context
            return self._send(413, {"error": {"message": "prompt is 9000 tokens, limit 8192",
                                              "type": "invalid_request_error", "param": None, "code": None}})
        if req.get("model") == "lategone":                    # oMLX: unknown model, reported after a slow start
            return self._send(200, {"error": {"message": "Model 'lategone' not found. Available models: a, b",
                                              "type": "not_found_error", "param": None, "code": None}})
        if req.get("model") == "textmodel":                   # llama-server: not a decision model
            return self._send(501, {"error": {"code": 501, "message": "not a decision model"}})
        answers = {}
        for qid, q in req["questions"].items():
            if q["type"] == "choice":
                keys = list(q["criteria"])
                answers[qid] = {"type": "choice", "choice": keys[0], "confidence": 1.0,
                                "probabilities": {k: float(i == 0) for i, k in enumerate(keys)}}
            elif q["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.7}
            else:
                answers[qid] = {"type": "score", "score": 0.0, "probabilities": {"0": 1.0}}
        self._send(200, {"model": req["model"], "answers": answers, "upstream_saw_model": req["model"],
                         "upstream_saw_auth": self.headers.get("authorization"),
                         "usage": {"input_tokens": 1, "output_tokens": 1}, "latency_ms": 1.0})


def _downloads() -> list[dict]:
    out = []
    for model, d in list(DOWNLOADS.items()):
        if d["state"] == "downloading":
            d["polls"] += 1
            if "fail" in model and d["polls"] > 1:
                del DOWNLOADS[model]
                continue
            if d["polls"] > 3 and "slow" not in model:
                d["state"] = "done"
        if d["state"] == "downloading":
            out.append({"id": model, "status": {"value": "downloading", "args": []}})   # no numbers: see /models/sse
        else:
            out.append({"id": model, "status": {"value": "unloaded" if d["state"] == "done" else "incomplete"}})
    return out


if __name__ == "__main__":
    port = int(sys.argv[1])
    if "--slow-start" in sys.argv:
        time.sleep(float(sys.argv[sys.argv.index("--slow-start") + 1]))
    print(f"fake upstream listening on {port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
