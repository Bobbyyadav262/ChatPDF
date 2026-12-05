"""Shared fixtures: a local fake of an OpenAI-compatible API (what Gemini, Groq,
OpenRouter, OpenAI and Ollama all speak), so provider code is tested end to end
through the real `openai` SDK without keys or network."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class FakeLLMServer:
    def __init__(self):
        self.reply = "You get 27 days of paid annual leave [S1]."
        self.finish_reason = "stop"
        self.requests: list[dict] = []
        self.models = ["chat-model", "models/second-model", "text-embedding-3-small", "free-model:free"]
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self._httpd.server_port}/v1"
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def close(self):
        self._httpd.shutdown()
        self._httpd.server_close()

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def _json(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _bad_key(self):
                if self.headers.get("Authorization") == "Bearer bad-key":
                    self._json(401, {"error": {"message": "Invalid API key", "type": "invalid_request_error"}})
                    return True
                return False

            def do_GET(self):
                if self._bad_key():
                    return
                if self.path.endswith("/models"):
                    data = [{"id": m, "object": "model", "created": 0, "owned_by": "test"} for m in server.models]
                    self._json(200, {"object": "list", "data": data})
                else:
                    self._json(404, {"error": {"message": "not found"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                server.requests.append(body)
                if self._bad_key():
                    return
                if body.get("model") == "missing-model":
                    self._json(404, {"error": {"message": "The model `missing-model` does not exist"}})
                    return
                base = {"id": "c1", "created": 0, "model": body.get("model", "")}
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    words = server.reply.split(" ")
                    pieces = [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]
                    for piece in pieces:
                        chunk = {**base, "object": "chat.completion.chunk",
                                 "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    last = {**base, "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": server.finish_reason}]}
                    self.wfile.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())
                else:
                    self._json(200, {**base, "object": "chat.completion",
                                     "choices": [{"index": 0, "finish_reason": server.finish_reason,
                                                  "message": {"role": "assistant", "content": server.reply}}],
                                     "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

        return Handler


@pytest.fixture
def fake_llm_server():
    server = FakeLLMServer()
    yield server
    server.close()
