# Team and contributions

Three interns worked on this project, each owning one area. The areas fit together as one pipeline: a request travels from the browser, through the gateway and engine (Member 3), over gRPC messages (Member 1), to the workers that hold the model weights and do the tensor-parallel maths (Member 2).

| Member | GitHub | Area |
|---|---|---|
| Member 1 (Jayaratna) | Jayratnashivasharan | Master-worker communication |
| Member 2 | nowryy | Model loading and distributed computation |
| Member 3 (Safhana) | Safhana | Inference management, API and deployment |

## Member 1 (Jayaratna): master-worker communication

Area of responsibility:

* The gRPC service and the Protocol Buffers message contract (`grid/proto/inference.proto`)
* The worker server (`grid/worker/server.py`) and the master's worker client (`grid/master/worker_client.py`)
* Repository setup

Contributions in the repository:

* Created the repository and made the initial commits with the project code and READMEs.
* The communication layer is covered by `tests/test_grpc.py` and by end-to-end runs of the whole cluster. Its contract is written down in `docs/interfaces.md` (Contract 1).

## Member 2: model loading and distributed computation

Area of responsibility:

* The safetensors weight loader with memory mapping and shard slicing (`grid/weights/`)
* The Llama model with tensor-parallel layers and all-reduce (`grid/model/`)
* The `torch.distributed` setup: Gloo on CPU (the NCCL path exists but was not tested)

Contributions in the repository:

* Added a root `.gitignore` and removed committed Python cache files (pull request #1).
* Added `tests/test_config.py` (pull request #2), `tests/test_loader.py` and `tests/test_hf_reference.py`, which compares the model with HuggingFace Llama.
* Added the gateway and gRPC test suites and the load-test summary script (`scripts/summarize_load_test.py`).
* Wrote `docs/interfaces.md`, `docs/TESTING.md`, `docs/LIMITATIONS.md` and the final documentation set.
* Ran the project from a fresh clone on Windows and recorded the test and load-test results (`docs/EVALUATION_REPORT.md`, section 3.3).

## Member 3 (Safhana): inference management, API and deployment

Area of responsibility:

* The paged KV cache (`grid/kvcache/`) and the continuous-batching engine (`grid/master/engine.py`)
* The FastAPI gateway with HTTP, SSE and WebSocket streaming, and the web interface (`grid/gateway/`)
* The Docker, Swarm and Kubernetes files (`deploy/`) and the load-test tool (`scripts/load_test.py`)

Contributions in the repository:

* Work on the branch `safhana/work`, and review of the final submission pull request.
* Her area is covered by `tests/test_paged_cache.py`, `tests/test_engine.py` and `tests/test_gateway.py`.

## Shared work

* Architecture and the interface contracts between the three areas (`docs/ARCHITECTURE.md`, `docs/interfaces.md`)
* Integration: running the whole system end to end, testing and documentation
* The final submission

## Working practices

* Work is done on branches and merged into `main` through pull requests.
* Commit messages use a short type prefix (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
* The final submission changes were reviewed by a teammate before merging.

## Use of AI assistance

An AI assistant (Claude, by Anthropic) was used as a mentor to explain concepts and to help write tests and documentation. Team members are expected to be able to explain the code they submit.