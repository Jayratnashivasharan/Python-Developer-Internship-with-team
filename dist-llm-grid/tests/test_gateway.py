"""Tests for the FastAPI gateway (HTTP, SSE and WebSocket) without starting any workers.

The real Engine needs running workers, so these tests replace it with a small fake that
produces a scripted stream of tokens. We use Starlette's TestClient WITHOUT the `with` statement,
which means the app's start-up code (and therefore the real engine) never runs.
"""
import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from grid.config import Settings
from grid.gateway.app import create_app
from grid.master.engine import QueueFull
from grid.model.config import ModelConfig
from grid.tokenizer import ByteTokenizer

HI = [72, 105]  # the bytes of "Hi"


class FakeEngine:
    """Pretends to be grid.master.engine.Engine."""

    def __init__(self, tokens=HI, ready=True, full=False):
        self.tokens, self.ready, self.full = tokens, ready, full
        self.worker_info = [{"rank": 0, "backend": "gloo", "device": "cpu", "address": "x:1"}]
        self.submitted, self.aborted = [], []

    def submit(self, prompt_ids, params):
        if self.full:
            raise QueueFull("queue is full")
        self.submitted.append((prompt_ids, params))
        return SimpleNamespace(generated=[], finish_reason=None, ttft_ms=1.5, arrival=time.perf_counter())

    async def stream(self, req):
        for t in self.tokens:
            req.generated.append(t)
            yield t
        req.finish_reason = "length"

    def abort(self, req):
        self.aborted.append(req)

    def stats(self):
        return {"requests": {"total": 3}, "tokens_generated": 7}


def make_client(engine=None):
    app = create_app(Settings(workers=["x:1"]))
    app.state.engine = engine or FakeEngine()
    app.state.tok = ByteTokenizer()
    app.state.mcfg = ModelConfig()
    return TestClient(app)          # no `with`: the real start-up code is skipped


# ---------- simple endpoints ----------

def test_health_is_ok_when_the_engine_is_ready():
    body = make_client(FakeEngine(ready=True)).get("/health").json()
    assert body["status"] == "ok"
    assert body["tensor_parallel_size"] == 1


def test_health_says_starting_before_the_engine_is_ready():
    assert make_client(FakeEngine(ready=False)).get("/health").json()["status"] == "starting"


def test_metrics_returns_the_engine_statistics():
    assert make_client().get("/metrics").json() == {"requests": {"total": 3}, "tokens_generated": 7}


def test_info_describes_the_model_and_cluster():
    info = make_client().get("/api/info").json()
    assert info["heads"] == 8 and info["kv_heads"] == 4
    assert info["tensor_parallel_size"] == 1
    assert info["ready"] is True


def test_home_page_is_served():
    r = make_client().get("/")
    assert r.status_code == 200
    assert "Distributed Memory Grid" in r.text


# ---------- POST /v1/generate ----------

def test_generate_returns_text_tokens_and_finish_reason():
    body = make_client().post("/v1/generate", json={"prompt": "hello", "max_new_tokens": 2}).json()
    assert body["text"] == "Hi"
    assert body["tokens"] == HI
    assert body["finish_reason"] == "length"


def test_generate_passes_the_sampling_settings_to_the_engine():
    eng = FakeEngine()
    make_client(eng).post("/v1/generate", json={"prompt": "a", "max_new_tokens": 5, "temperature": 0.7, "top_k": 3})
    prompt_ids, params = eng.submitted[0]
    assert prompt_ids[0] == 256 and prompt_ids[1:] == [97]    # <bos> + the byte of "a"
    assert (params.max_new_tokens, params.temperature, params.top_k) == (5, 0.7, 3)


@pytest.mark.parametrize("bad", [
    {"prompt": ""},                                  # empty prompt
    {"prompt": "x", "max_new_tokens": 0},            # must be at least 1
    {"prompt": "x", "max_new_tokens": 5000},         # above the limit of 4096
    {"prompt": "x", "temperature": 9},               # above the limit of 5
    {"prompt": "x", "top_k": -1},                    # negative
    {},                                              # missing prompt
])
def test_generate_rejects_invalid_requests_with_422(bad):
    assert make_client().post("/v1/generate", json=bad).status_code == 422


def test_generate_returns_503_when_the_queue_is_full():
    r = make_client(FakeEngine(full=True)).post("/v1/generate", json={"prompt": "x"})
    assert r.status_code == 503


# ---------- POST /v1/generate/stream (server-sent events) ----------

def test_stream_sends_one_event_per_token_then_a_done_event():
    r = make_client().post("/v1/generate/stream", json={"prompt": "x"})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
    assert [e["text"] for e in events[:-1]] == ["H", "i"]
    assert events[-1]["done"] is True and events[-1]["finish_reason"] == "length"


# ---------- WebSocket /ws/generate ----------

def test_websocket_streams_tokens_then_done():
    with make_client().websocket_connect("/ws/generate") as ws:
        ws.send_json({"prompt": "hello", "max_new_tokens": 2})
        first, second, done = ws.receive_json(), ws.receive_json(), ws.receive_json()
    assert (first["type"], first["token_id"], first["text"]) == ("token", 72, "H")
    assert (second["type"], second["text"]) == ("token", "i")
    assert done["type"] == "done" and done["tokens"] == 2 and done["finish_reason"] == "length"


def test_websocket_keeps_working_after_a_bad_request():
    with make_client().websocket_connect("/ws/generate") as ws:
        ws.send_text("this is not json")
        err = ws.receive_json()
        assert err["type"] == "error" and "bad request" in err["message"]
        ws.send_json({"prompt": "hello"})              # the same connection still works
        assert ws.receive_json()["type"] == "token"


def test_websocket_reports_a_full_queue_as_an_error_frame():
    with make_client(FakeEngine(full=True)).websocket_connect("/ws/generate") as ws:
        ws.send_json({"prompt": "hello"})
        assert ws.receive_json() == {"type": "error", "message": "queue is full"}


def test_websocket_serves_several_requests_on_one_connection():
    with make_client().websocket_connect("/ws/generate") as ws:
        for _ in range(2):
            ws.send_json({"prompt": "hello"})
            frames = [ws.receive_json() for _ in range(3)]
            assert [f["type"] for f in frames] == ["token", "token", "done"]
