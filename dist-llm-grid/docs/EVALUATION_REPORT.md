# Final Evaluation Report - Distributed Memory Grid for Real-Time LLM Inference

Prepared for: Zaalima Development Pvt. Ltd. | Version: v1.0 (final submission)

## 0. How to read this report

Each claim says **where the evidence is** and whether it was **verified** (run and passed) or **not verified** (written but never run).
Benchmark numbers always state the machine that produced them. Numbers from one machine must not be read as the speed of another.

## 1. Mid-project review (end of Week 2)

| Criterion | Status | Evidence |
|---|---|---|
| Network topology and master-worker communication operational | Verified | `grid/proto/inference.proto`, `grid/master/worker_client.py`, `grid/worker/server.py`; `/health` and the Cluster tab list every rank; `tests/test_grpc.py` (6 tests against a fake worker); end-to-end run with 2 real workers |
| Tensor parallelism distributes weights without data loss | Verified | `tests/test_tensor_parallel.py`: logits for 2 and 4 workers equal a single worker (tolerance 1e-4); `tests/test_loader.py` shows shard halves rebuild each weight exactly; `tests/test_hf_reference.py` shows the model equals HuggingFace Llama within 1e-3 |
| Initial KV-cache manager works | Verified | `tests/test_paged_cache.py`; KV usage returns to 0% after every run (no leaks) |

## 2. Final review (end of Week 4)

| Criterion | Status | Evidence |
|---|---|---|
| Engine generates tokens across multiple workers | Verified on one computer | 2 worker processes (Gloo, CPU); all load-test requests succeeded. **Not verified** on several physical machines |
| Continuous batching and KV-cache optimisation | Verified | `tests/test_engine.py` (including mixed batches equal separate runs), `tests/test_paged_cache.py`; average batch size above 10 under load (section 3) |
| Real-time API and token streaming | Verified | `tests/test_gateway.py` (19 tests) and manual use of the web app |
| Docker, Swarm and Kubernetes deployment | **Not verified** | Files in `deploy/` were checked against the code but never built or deployed. See `DEPLOYMENT.md` |
| NCCL on NVIDIA GPUs | **Not verified** | No GPU was available. The code selects NCCL automatically when CUDA exists |
| Architecture documentation and deployment scripts | Done | `ARCHITECTURE.md`, `interfaces.md`, `DEPLOYMENT.md`, `TESTING.md`, `LIMITATIONS.md` |

## 3. Load-test results

All runs use the same command shape:

```bash
python scripts/load_test.py --concurrency 16 --requests 48 --max-new-tokens 32 --out docs/load_test_<name>.json
```

Setting: tensor-parallel size 2 (Gloo backend), the random 4-layer demo model, all workers on one computer.

### 3.1 Reference run A (original author's sandbox)

Environment: 1 shared CPU core in a sandbox, 24 concurrent WebSocket clients, 72 requests of 32 new tokens. Raw data: `docs/load_test_tp2_cpu.json`.

| Metric | Value |
|---|---|
| Success | 72 of 72 |
| Throughput | 605.5 tokens/s (20.37 requests/s) |
| TTFT p50 / p95 / p99 (client side) | 292.2 / 762.6 / 915.8 ms |
| End-to-end latency p50 / p95 | 977.3 / 1516.2 ms |
| Step time (server) avg / p95 | 19.07 / 33.32 ms |
| Inter-node overhead (gRPC plus scheduling) avg / p95 | 2.07 / 3.76 ms |
| All-reduce time per step, avg | 10.03 ms |

### 3.2 Reference run B (release verification, 27 Dec 2026)

Environment: Linux container, 1 vCPU (Intel Xeon 2.10 GHz), about 4 GB RAM, Python 3.12, PyTorch 2.16 (CPU). **This is not a team laptop.**
Three consecutive runs against one running cluster, 16 concurrent clients, 48 requests of 32 tokens each. Run 1 includes start-up warm-up.

| Run | Succeeded | Throughput | TTFT p50 / p95 | Latency p50 / p95 |
|---|---|---|---|---|
| 1 (warm-up) | 48 of 48 | 348.8 tokens/s | 86.7 / 1569.7 ms | 930.3 / 2417.4 ms |
| 2 | 48 of 48 | 621.8 tokens/s | 63.1 / 97.3 ms | 715.9 / 786.8 ms |
| 3 | 48 of 48 | 671.3 tokens/s | 60.3 / 156.8 ms | 700.7 / 841.3 ms |

Server-side view after all three runs (144 requests, 4150 tokens, 300 steps, 0 failed):

| Metric | Value |
|---|---|
| Step time avg / p95 | 26.3 / 35.6 ms |
| Worker compute avg | 23.7 ms |
| All-reduce time per step, avg / p95 | 10.6 / 18.1 ms |
| Inter-node overhead (gRPC plus scheduling) avg / p95 | 2.6 / 4.4 ms |
| Average batch size | 13.93 sequences per step |
| KV-cache usage at the end | 0.0% (all blocks returned) |

### 3.3 Team laptop measurements

No load-test run was recorded on a team member's own computer for this submission, so the numbers above come from two Linux
environments only (3.1 and 3.2). They show how the system behaves (batching, queueing, share of time spent communicating), not the
speed a particular laptop, GPU or multi-machine cluster would reach.

To add a measurement from your own computer, run the load test three times and let the helper script build the table:

```bash
python run.py                                                                  # terminal 1
python scripts/load_test.py --concurrency 16 --requests 48 --max-new-tokens 32 --out docs/load_test_mine_1.json   # terminal 2
python scripts/load_test.py --concurrency 16 --requests 48 --max-new-tokens 32 --out docs/load_test_mine_2.json
python scripts/load_test.py --concurrency 16 --requests 48 --max-new-tokens 32 --out docs/load_test_mine_3.json
python scripts/summarize_load_test.py docs/load_test_mine_1.json docs/load_test_mine_2.json docs/load_test_mine_3.json --cpu "your CPU model" --ram-gb 16
```

The first run is treated as warm-up. Paste the printed table into this section.

### 3.4 What the numbers mean

| Metric | Meaning |
|---|---|
| TTFT (time to first token) | Wait before the first word appears. Under heavy load it is mostly **queueing** for one of the 16 batch slots, not network cost |
| Step time | One generation step for the whole batch. Each step produces one token for every running request |
| All-reduce time | Time the workers spend adding their partial results. This is the price of splitting every layer across workers |
| Inter-node overhead | gRPC messages from master to workers plus scheduling |
| Average batch size | How many requests shared each step. A value above 1 shows continuous batching working |
| KV-cache usage | Share of the cache blocks in use. It must return to 0% when no request is running |

Reading the data: about 40% of a step is the workers combining results (10.6 of 26.3 ms). With only 1 CPU core shared by two workers, the
absolute speed here is not representative of separate machines or GPUs.

## 4. Limitations and future work

See `LIMITATIONS.md`. In short: no real multi-machine or GPU run, deployment files unverified, tiny random model, embeddings replicated on every worker,
no fused attention kernel, no fault recovery and no gateway authentication.
