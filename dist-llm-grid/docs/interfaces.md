# Interface Contracts

Status: **v1.0** - written from the code and checked against the automatic tests.
Review: through the pull request that introduced this file.

This document records what each part of the system promises to the others. If you change anything
described here, open a pull request that edits this file and the code together, and have another team member review it.
Nobody changes a message format or a shard rule silently.

| Contract | Owner | Reviewers |
|---|---|---|
| 1. gRPC control messages (master <-> worker) | Member 1 (Jayaratna, left the project; now maintained by Members 2 and 3) | Members 2 and 3 |
| 2. Weight shards and the worker group | Member 2 | Member 3 |
| 3. Engine and public API (gateway <-> engine <-> browser) | Member 3 (Safhana) | Member 2 |

```
Browser --WebSocket--> Gateway + Engine (master) --gRPC Step--> Worker 0 <--all-reduce--> Worker 1
                                                 --gRPC Step--> Worker 1
```

Two kinds of traffic exist, and they must never be mixed:

* **Control plane (gRPC):** small messages from the master to every worker.
* **Data plane (torch.distributed):** activation tensors exchanged directly between workers (Gloo on CPU, NCCL on NVIDIA GPU).
  Tensor data never travels over gRPC.

---

## Contract 1 - gRPC control messages (original owner: Member 1)

Source of truth: `grid/proto/inference.proto`. If this table and the file disagree, the file wins and this table is a bug.

Service `Worker`:

| RPC | Request | Reply | Purpose |
|---|---|---|---|
| `Step` | `StepRequest` | `StepReply` | Run one forward pass for every active sequence |
| `Health` | `HealthRequest` | `HealthReply` | Is the worker ready, and what is it running on? |

`SeqStep` (one sequence inside a step):

| Field | Type | Meaning |
|---|---|---|
| `seq_id` | int64 | Id of the request |
| `token_ids` | repeated int32 | The whole prompt (prefill) **or** the last generated token (decode) |
| `start_pos` | int32 | Absolute position of `token_ids[0]` in the sequence |
| `block_table` | repeated int32 | KV-cache blocks owned by this sequence |
| `temperature` | float | 0 means greedy |
| `top_k` | int32 | 0 means disabled |

`StepRequest`: `step_id` (int64) and `seqs` (repeated `SeqStep`).

`StepReply`:

| Field | Type | Meaning |
|---|---|---|
| `step_id` | int64 | Echo of the request |
| `rank` | int32 | Which worker answered |
| `next_tokens` | repeated int32 | One per sequence, **in the same order as `StepRequest.seqs`**; sampled on rank 0 |
| `compute_ms` | double | Wall time of the forward pass on this worker |
| `comm_ms` | double | Time spent inside collectives (all-reduce) |

`HealthReply`: `ready`, `rank`, `world_size`, `backend` ("gloo" or "nccl"), `device` ("cpu" or "cuda"), `free_kv_blocks`.

Rules:

1. The master sends the **same** `StepRequest` to **every** worker for each step. All workers must receive the same sequences in the same order, otherwise the all-reduce inside the model will mismatch.
2. Only rank 0's `next_tokens` are authoritative.
3. A prefill step and decode steps use the same message. The difference is only how many tokens are in `token_ids` and the value of `start_pos`.
4. KV-cache blocks are allocated by the **master**. Workers only use the block ids they are given.

Behaviour when things go wrong (from `grid/master/worker_client.py` and `grid/master/engine.py`, exercised by `tests/test_grpc.py`):

* **Start-up:** the master polls `Health` on every worker with growing pauses (0.5 s up to 3 s) until all report `ready`, or gives up after the
  start-up limit (default 120 s) with `TimeoutError`.
* **Rank check:** if a worker reports a different rank than its position in `GRID_WORKERS`, start-up fails with an error saying the list must be in rank order.
* **Step timeout:** each `Step` call has a deadline (`GRID_STEP_TIMEOUT`, default 60 s). When it passes, gRPC raises `DEADLINE_EXCEEDED`.
* **Failed step:** the engine fails **every request in that batch** (each client receives an error) and keeps serving new requests. There is no automatic retry.
  After a worker crash the surviving workers may be blocked inside a collective, so the cluster should be restarted.

---

## Contract 2 - Weight shards and the worker group (owner: Member 2)

Source of truth: `grid/weights/loader.py`, `grid/model/parallel.py`, `grid/model/config.py`.

### Checkpoint format

* HuggingFace Llama layout with `config.json` plus either one `model.safetensors` file or several files with a `model.safetensors.index.json`.
* Tensor names follow HuggingFace naming (for example `model.layers.0.self_attn.q_proj.weight`).
* Files are opened with `safe_open` (memory mapped). A worker reads **only its own slice** with `get_slice`, so it never holds the full model in RAM.
* If `lm_head.weight` is absent, the loader reuses `model.embed_tokens.weight`.
* A missing tensor raises `KeyError`. A folder with no `.safetensors` file raises `FileNotFoundError`.

### Sharding rules

A weight is stored as `(output features, input features)`.

| Weights | Split | PyTorch dimension | Name in code | Needs all-reduce? |
|---|---|---|---|---|
| `q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj` | by output features (rows) | dim 0 | column-parallel | no |
| `o_proj`, `down_proj` | by input features (columns) | dim 1 | row-parallel | **yes, after the layer** |
| `embed_tokens`, all norm weights, `lm_head` | not split, copied to every worker | none | replicated | no |

Worker `r` of `W` keeps slice `[r * n / W, (r + 1) * n / W)` of the split dimension.
Each layer therefore performs two all-reduces: after `o_proj` (attention) and after `down_proj` (feed-forward).

### Divisibility constraint

`world_size` must divide **all** of: `num_attention_heads`, `num_key_value_heads`, `intermediate_size`.
`ModelConfig.validate_tp(world_size)` checks them in that order and stops at the first failure.
It is called by `run.py` before any worker starts, and again when the model is built.

### Worked shapes (default demo model: hidden 128, 8 heads, 4 KV heads, head size 16, FFN 352)

| Weight | Full shape | Per worker, 2 workers | Per worker, 4 workers |
|---|---|---|---|
| `q_proj` | (128, 128) | (64, 128) | (32, 128) |
| `k_proj`, `v_proj` | (64, 128) | (32, 128) | (16, 128) |
| `gate_proj`, `up_proj` | (352, 128) | (176, 128) | (88, 128) |
| `o_proj` | (128, 128) | (128, 64) | (128, 32) |
| `down_proj` | (128, 352) | (128, 176) | (128, 88) |

### The worker group

* Each worker process is identified by `rank` (0 to `world_size - 1`) and joins a `torch.distributed` group.
* Rendezvous address defaults to `127.0.0.1:29500`.
* Backend: **NCCL** if CUDA is available, otherwise **Gloo** (CPU). Only Gloo has been tested.
* `dtype` defaults to float32.

### Verified by tests

* `tests/test_tensor_parallel.py`: 2 and 4 workers produce the same logits as 1 worker.
* `tests/test_grpc.py` and `tests/test_gateway.py`: Contracts 1 and 3 against a fake worker and a fake engine.
* `tests/test_config.py`: divisibility checks and error messages.
* `tests/test_loader.py`: shard halves rebuild the full weight; error cases.
* `tests/test_hf_reference.py`: logits match HuggingFace Llama within 1e-3 for prefill and incremental decode (small random model, float32, CPU, 1 worker).

### Known limitations

* Embeddings and `lm_head` are replicated, which costs memory on every worker (no vocab-parallel layer).
* The divisibility check in `_read` uses `assert`, which Python skips under `-O`. Should become `ValueError`.
* NCCL and multi-machine runs are untested.

---

## Contract 3 - Engine and public API (owner: Member 3)

Source of truth: `grid/master/engine.py`, `grid/gateway/app.py`.

### Engine (Python, used by the gateway)

| Call | Meaning |
|---|---|
| `Engine(settings, eos_id, vocab_size, max_len)` | Create the master |
| `await engine.start(wait_s)` / `await engine.stop()` | Connect to workers and begin / end the scheduling loop |
| `engine.submit(prompt_ids, SamplingParams)` | Queue a request; returns a `Request`. Raises `QueueFull` if the queue is full |
| `async for token_id in engine.stream(request)` | Yields generated token ids one at a time; raises `RuntimeError` if generation fails; releases the request on exit |
| `engine.abort(request)` | Cancel and return the request's KV blocks |
| `engine.stats()` | Metrics snapshot (dict) |

`SamplingParams`: `max_new_tokens` (default 64), `temperature` (default 0.0), `top_k` (default 0), `stop_on_eos` (default True).

Scheduling rule: one iteration produces exactly one new token for every active sequence. Before each iteration the engine returns finished
sequences' KV blocks, admits waiting requests while batch slots, the prefill token budget and free KV blocks allow, and sends one batch to all workers.

### Public API (browser and scripts)

WebSocket `/ws/generate`:

```
client -> server   {"prompt": "Hello", "max_new_tokens": 64, "temperature": 0.8, "top_k": 40}
server -> client   {"type": "token", "token_id": 12, "text": "a"}          (repeated)
server -> client   {"type": "done", "finish_reason": "length", "ttft_ms": 14.2, "tokens": 64}
server -> client   {"type": "error", "message": "..."}                     (on failure)
```

HTTP: `POST /v1/generate`, `POST /v1/generate/stream` (server-sent events), `GET /metrics`, `GET /health`, interactive documentation at `/docs`.

Behaviour details (verified by `tests/test_gateway.py`):

* `finish_reason` is `length` (reached `max_new_tokens`), `stop` (the model produced its end-of-sequence token), `error` (a worker step failed) or `shutdown`.
* **Invalid input** (empty prompt, `max_new_tokens` outside 1 to 4096, `temperature` outside 0 to 5, negative `top_k`) returns **HTTP 422**. A prompt plus `max_new_tokens` longer than the model's context also returns 422.
* **Queue full** returns **HTTP 503**. On the WebSocket it is an `error` frame and the connection stays open for the next request.
* **Bad JSON** on the WebSocket returns an `error` frame beginning `bad request:` and the connection stays open.
* A WebSocket may carry many requests one after another. Closing it aborts the request in progress and frees its KV blocks.
* `POST /v1/generate` returns 502 if a worker fails while generating.

---

## Changing a contract

1. Open a pull request that edits **this file and the code** together.
2. Request review from all three members.
3. Do not merge until each owner of an affected contract has approved.
4. Mention the change in the pull request title, for example `contract: add field X to StepRequest`.

## Integration checkpoints

| # | Check | Done when |
|---|---|---|
| 1 | Workers start and report health | `/health` returns ok and the Cluster tab lists both ranks |
| 2 | One request end to end | A prompt typed in the Playground streams tokens |
| 3 | Many requests at once | Load test runs with no failures; Dashboard "avg batch size" rises above 1 |
| 4 | All automatic tests | `python -m pytest tests -q` passes on a fresh clone |
| 5 | Containers | `docker compose up` starts the same cluster (not yet verified) |
