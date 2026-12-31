# Testing

## How to run

```bash
python -m pip install -r requirements-dev.txt     # pytest, httpx, ruff, transformers
python -m pytest tests -q                         # all tests (about 30 to 60 seconds)
python -m pytest tests/test_loader.py -q          # one file
ruff check grid tests scripts                     # code style check
```

Run these from the folder that contains `run.py`. A good result ends with a line like `50 passed`.
`passed` means the test's claim held. `failed` shows the line and the values that differed. `skipped` means a
library was missing (for example `transformers`), so that test did not run.

## What each test file proves

| File | Tests | What a pass proves |
|---|---|---|
| `test_tensor_parallel.py` | 3 | Running the model on 2 or 4 workers gives the same logits as on 1 worker (tolerance 1e-4). Each worker loads only its own shard of the weights |
| `test_hf_reference.py` | 3 | Our model matches **HuggingFace's Llama** on identical weights (tolerance 1e-3), both when reading a prompt and when decoding one token at a time through the KV cache. A deliberately damaged weight is detected |
| `test_config.py` | 6 | `validate_tp` accepts worker counts that divide heads, KV heads and FFN size, and rejects the others naming the failing field |
| `test_loader.py` | 8 | The loader finds weight files (single file and sharded index), row and column shards rebuild the full weight exactly, uneven splits are rejected, a missing weight raises a clear error, and a missing `lm_head` falls back to the embeddings |
| `test_paged_cache.py` | 3 | KV blocks are handed out and returned correctly, with no leaks |
| `test_engine.py` | 2 | Continuous batching: requests join and leave a running batch, and a mixed batch gives the same numbers as separate runs |
| `test_grpc.py` | 6 | Messages survive serialisation. A fake worker answers `Health` and `Step` correctly, in request order. A wrong rank is rejected. An absent worker causes a timeout. A slow worker causes `DEADLINE_EXCEEDED` |
| `test_gateway.py` | 19 | `/health`, `/metrics`, `/api/info` and the web page work. `/v1/generate` returns text and tokens, passes sampling settings on, rejects invalid input with 422 and a full queue with 503. The SSE stream and the WebSocket send tokens then a done frame, survive bad requests and serve several requests on one connection |
| **Total** | **50** | |

The gateway and gRPC tests use fakes (a fake engine and a fake worker), so they need no model and run in seconds.
The tensor-parallel and HuggingFace tests run a real small model.

## What the tests do NOT prove

* **Real hardware.** Everything ran on CPU with the Gloo backend on one computer. NCCL on NVIDIA GPUs and runs across several machines are untested.
* **Real models.** The HuggingFace comparison uses a small random model (2 layers), not a downloaded checkpoint such as TinyLlama.
* **Containers.** Nothing here builds or starts Docker, Swarm or Kubernetes.
* **Speed.** Tests check correctness. Performance is measured separately with the load test (see `EVALUATION_REPORT.md`).
* **Fault recovery.** A step that fails is reported as an error, but there is no test that the cluster recovers after a worker crash.

## Manual checks used in addition

| Check | How | Result |
|---|---|---|
| Start the whole system | `python run.py`, wait for `READY` | Two workers (Gloo, CPU) and the gateway start; Playground streams tokens |
| App from a fresh clone | `git clone`, new virtual environment, `python run.py` (29 Dec 2026, Windows) | Started, READY, Playground streamed tokens, Dashboard and Cluster tabs correct |
| Every endpoint | `/health`, `/docs`, `/metrics`, `/v1/generate`, WebSocket | All respond |
| Concurrency | `python scripts/load_test.py --concurrency 16 --requests 48` | All requests succeeded; average batch size above 1 (continuous batching seen live) |

## Results log

Add a row each time the full suite is run on a new machine. Only runs that really happened are listed.

| Where | Environment | Command | Result |
|---|---|---|---|
| Member 2's laptop | Windows, Python 3.13, CPU | `python -m pytest tests -q` (original suite) | 8 passed |
| Member 2's laptop | Windows, Python 3.13, CPU | `python -m pytest tests/test_hf_reference.py -q` | 3 passed |
| Member 2's laptop | Windows, Python 3.13, CPU | `python -m pytest tests -q` (original + config + HuggingFace tests) | 17 passed |
| Member 2's laptop, **fresh clone from GitHub** (29 Dec 2026) | Windows 10, Python 3.13.5, PyTorch 2.16 (CPU) | `python -m pytest tests -q` | **50 passed** |
| Reference Linux container (27 Dec 2026) | Python 3.12.3, PyTorch 2.16 (CPU), transformers 5.27 | `python -m pytest tests -q` | **50 passed, 0 skipped** |
| Reference Linux container (27 Dec 2026) | same | `ruff check grid tests scripts` | All checks passed |
