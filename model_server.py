"""Single-process Qwen inference server shared by the notebook and both UIs."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import copilot_core as core

HOST = "127.0.0.1"
PORT = 8765
MODEL = core.load_required_gpu_model(
    repo_id="unsloth/Qwen3.5-2B-GGUF",
    filename="Qwen3.5-2B-Q4_K_M.gguf",
    context_size=6000,
)
INFERENCE_LOCK = threading.Lock()

class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ready", "model": "Qwen3.5-2B-Q4_K_M"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/chat":
            self._send_json(404, {"error": "not found"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 2_000_000:
                raise ValueError("Invalid request body size.")
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a non-empty list.")
            max_tokens = int(payload.get("max_tokens", 400))
            max_tokens = max(16, min(max_tokens, 1200))
            with INFERENCE_LOCK:
                result = MODEL.create_chat_completion(
                    messages=messages,
                    max_tokens=max_tokens,
                )
            answer = result["choices"][0]["message"]["content"]
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("Qwen returned an empty answer.")
            self._send_json(200, {"answer": answer.strip()})
        except Exception as exc:
            self._send_json(500, {"error": f"Qwen inference failed: {type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):
        print("[model-server] " + (fmt % args), flush=True)

print(f"Qwen model server ready on http://{HOST}:{PORT}", flush=True)
ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
