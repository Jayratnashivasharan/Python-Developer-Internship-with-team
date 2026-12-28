# Limitations and honest scope

This page lists what the project does **not** do, so nobody has to guess. Items are grouped by how much they matter.

## What was demonstrated, and what was not

| Claim | Status |
|---|---|
| Model weights are split across workers and the output is correct | **Demonstrated** (2 and 4 CPU workers match 1 worker; 1 worker matches HuggingFace Llama on a small random model) |
| Workers communicate over gRPC and exchange activations with `torch.distributed` | **Demonstrated** on one computer (Gloo, CPU) |
| Many users share the cluster through continuous batching | **Demonstrated** (average batch size above 10 under load) |
| Tokens stream to a browser in real time | **Demonstrated** |
| Works on NVIDIA GPUs with NCCL | **Not tested.** The code selects NCCL automatically when CUDA exists, but no GPU was available |
| Works across several physical machines | **Not tested.** Workers were processes on one computer, so "inter-node latency" is really process-to-process latency |
| Docker, Docker Swarm and Kubernetes deployment | **Not verified.** The files exist and match the code, but nobody built or deployed them |
| Works with real, large models | **Not tested.** Only the tiny random demo model and a 2-layer random HuggingFace model were used |

## Technical limitations

* **Memory is not fully split.** Embeddings and `lm_head` are copied to every worker. A vocabulary-parallel layer would split them, which matters for models with large vocabularies.
* **No fused paged-attention kernel.** Attention gathers keys and values from the cache with ordinary PyTorch operations. A fused kernel would be faster.
* **No fault tolerance.** If a worker fails, requests in that batch receive an error and the surviving workers may be stuck waiting. The cluster should be restarted. There is no automatic recovery or replacement.
* **One master.** The gateway and engine form a single point of failure.
* **Conservative memory reservation.** A request reserves KV blocks for its prompt plus all its allowed new tokens when it starts. This guarantees it cannot run out mid-answer, but it leaves less room for other requests than an adaptive scheme would.
* **No prefix caching or preemption.**
* **Security.** The gateway has no authentication, and gRPC runs without TLS. This is acceptable for a local demonstration and not for a public deployment.
* **The demo tokenizer is a byte tokenizer** and the demo weights are random, so generated text is meaningless by design.
* **Divisibility.** The number of workers must divide the attention heads, KV heads and FFN size (checked at start-up).
* **Small implementation detail.** The divisibility check in `grid/weights/loader.py` uses `assert`, which Python skips when run with `-O`. A `ValueError` would be safer.

## Measurement limitations

* Reported benchmark numbers come from small CPU-only environments. They show the system's behaviour (batching, queueing, communication share), not what a GPU cluster would achieve.
* Process memory use was not measured. The dashboard reports KV-cache usage only.

## Process notes

* Member 1 left the project after creating the repository, so the gRPC and worker-server code is maintained by the remaining members.
* Some pull requests were merged without a second reviewer. See `TEAM.md`.
