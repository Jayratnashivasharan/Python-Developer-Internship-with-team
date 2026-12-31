# Distributed Memory Grid for Real-Time LLM Inference

A distributed LLM inference engine written in **Python, PyTorch, gRPC and asyncio**. It splits a language model's weights
across several worker processes (**tensor parallelism**), keeps their memory tidy with a **paged KV cache**, serves
many users at once with **continuous batching**, and streams the answer word by word over **WebSockets**.

> **Honest scope.** This is a working **demonstration on one computer**. The "nodes" are separate worker processes
> running on the CPU, and the bundled demo model is tiny with random weights, so its text is gibberish by design.
> The goal is to show the distributed system working: sharding, communication, batching and streaming.
> See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for exactly what is and is not proven.

## Status at a glance

| Area | Status |
|---|---|
| Master-worker communication (gRPC + Protocol Buffers) | Working, tested |
| Shard-only weight loading (safetensors + memory mapping) | Working, tested |
| Tensor parallelism with `torch.distributed` (Gloo, CPU) | Working, tested; output matches HuggingFace Llama |
| Paged KV cache | Working, tested |
| Continuous batching | Working, tested; seen live in the load test |
| FastAPI gateway, SSE and WebSocket streaming, web UI | Working, tested |
| Load test and live metrics (TTFT, step time, all-reduce, gRPC overhead) | Working |
| NCCL (NVIDIA GPU) | Code path exists, **not tested** (no GPU available) |
| Docker / Swarm / Kubernetes files | Written, **not verified** by the team |
| Several physical machines | **Not tested** |

## Requirements

* Python **3.10 or newer** (tested on 3.12 and 3.13)
* About 2 GB of free disk for PyTorch. **No GPU needed.**
* Windows, macOS or Linux

## Quick start

Run these commands from inside this folder (the one that contains `run.py`).

**Windows (PowerShell)**
```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python run.py
```
If PowerShell refuses to activate the environment, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Wait for `[run] READY -> http://localhost:8000`. Your browser opens the web app. Press **Ctrl+C** to stop everything.
The first start creates the tiny demo model automatically.

> Always type `python -m pip`, not `pip`. On some machines plain `pip` belongs to a different Python than `python`,
> and the packages end up in the wrong place.

Options: `python run.py --tp 4 --port 9000 --no-browser`. A real model: `python run.py --model-dir /path/to/Llama --tokenizer /path/to/Llama`
(see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)).

## The web app (http://localhost:8000)

| Tab | What it does |
|---|---|
| **Playground** | Chat with the cluster; tokens stream live; temperature, top-k and length controls; Stop button |
| **Dashboard** | Live tokens/s, running and waiting requests, TTFT, step time, all-reduce time, gRPC overhead, KV-cache usage |
| **Load test** | Sends N concurrent requests from the browser and reports TTFT p50/p95/p99, throughput and latency |
| **Cluster & API** | Model details, worker ranks and backends, API reference |

## Screenshots

| Playground | Cluster and API |
|---|---|
| ![Playground streaming tokens](docs/images/playground.png) | ![Model and workers](docs/images/cluster.png) |

| Dashboard after a load test (144 requests, 0 failed) | Running requests during the load test |
|---|---|
| ![Dashboard](docs/images/dashboard_after_load_test.png) | ![Charts during load test](docs/images/dashboard_charts_during_load_test.png) |

## Other commands

```bash
python scripts/ws_client.py "Hello"                                   # streaming client in the terminal
python scripts/load_test.py --concurrency 16 --requests 48 --out docs/load_test_mine_1.json   # run 3 times (_1, _2, _3)
python scripts/summarize_load_test.py docs/load_test_mine_1.json docs/load_test_mine_2.json docs/load_test_mine_3.json --cpu "your CPU" --ram-gb 16
python -m pip install -r requirements-dev.txt                         # test and lint tools
python -m pytest tests -q                                             # run all automatic tests
ruff check grid tests scripts                                         # code style check
```

## API

* `WS /ws/generate`: send `{"prompt": "...", "max_new_tokens": 64, "temperature": 0.7, "top_k": 40}`. You receive
  `{"type":"token","token_id":..,"text":..}` frames, then `{"type":"done","finish_reason":..,"ttft_ms":..,"tokens":..}`.
  Failures arrive as `{"type":"error","message":..}`.
* `POST /v1/generate` (JSON), `POST /v1/generate/stream` (server-sent events), `GET /health`, `GET /metrics`, `GET /api/info`.
* Interactive API documentation: `http://localhost:8000/docs`.

## Project layout

```
grid/
  config.py            settings read from environment variables
  tokenizer.py         byte tokenizer (demo) and optional HuggingFace tokenizer
  proto/               gRPC contract (inference.proto) and generated stubs
  model/               Llama architecture and tensor-parallel layers
  weights/             safetensors shard loader and tiny-model generator
  kvcache/             paged block allocator
  worker/              gRPC worker server and model runner (one tensor-parallel rank)
  master/              engine (continuous batching), worker client, metrics
  gateway/             FastAPI app (HTTP, SSE, WebSocket) and the static web UI
run.py                 one-command launcher: workers, gateway and browser
scripts/               load_test.py, ws_client.py, summarize_load_test.py (turns results into a report table)
tests/                 automatic tests (see docs/TESTING.md)
deploy/                Docker, Swarm and Kubernetes files
docs/                  architecture, interfaces, testing, deployment, evaluation, limitations, team
models/tiny-llama/     the small random demo model
```

## Documentation

| File | Read it for |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | How the system is designed and why |
| [`docs/interfaces.md`](docs/interfaces.md) | The contracts between master, workers and API |
| [`docs/TESTING.md`](docs/TESTING.md) | What every test proves, and the results log |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Running on several machines, Docker, Swarm, Kubernetes, all settings |
| [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md) | Milestone review and load-test results |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | Honest list of what is not done |
| [`docs/TEAM.md`](docs/TEAM.md) | Who did what |

## Troubleshooting

| Problem | Fix |
|---|---|
| `Missing packages: torch, grpcio...` | You are not in the virtual environment, or you installed with plain `pip`. Activate the venv and run `python -m pip install -r requirements.txt` |
| `file or directory not found: tests` or `run.py` not found | You are in the wrong folder. Go to the folder that contains `run.py` |
| `Port 8000 is already in use` | `python run.py --port 8001` |
| Windows Firewall pop-up | Click **Allow**. The workers talk over local ports |
| `failed to connect to [HOSTNAME]:29500` warning at start-up | Harmless on Windows. PyTorch tries the hostname first, then recovers |
| No `torch` version found while installing | Your Python may be too new for the available wheels. Use Python 3.12 |
| Text looks like random symbols | Expected. The demo model has random weights |
