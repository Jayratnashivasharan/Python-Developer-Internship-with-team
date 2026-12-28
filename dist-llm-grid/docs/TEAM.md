# Team and contributions

Three interns worked on this project. Edit this page so it matches your own records. Names and the Git history are the source of truth.

| Member | Area | GitHub |
|---|---|---|
| Member 1 | Master-worker communication, gRPC, Protocol Buffers, repository setup | Jayratnashivasharan |
| Member 2 | Model loading, tensor parallelism, `torch.distributed`, tests and documentation | nowryy |
| Member 3 | KV cache, continuous batching, API gateway, deployment | Safhana |

## Member 1 (Jayaratna)

* Created the GitHub repository and committed the initial project code.
* Left the project after setting up the repository. The communication code he was responsible for (gRPC, Protocol Buffers, worker server) is in the repository and is covered by the tests and the end-to-end runs.

## Member 2

* Added a root `.gitignore` and removed committed Python cache files (pull request #1).
* Added `tests/test_config.py` (pull request #2), then `tests/test_loader.py` and `tests/test_hf_reference.py` (comparison against HuggingFace Llama).
* Wrote `docs/interfaces.md` and the final documentation set.
* Ran the system and its tests on Windows (Python 3.13) and recorded the results in `TESTING.md`.
* Added the gateway and gRPC test suites and the load-test summary script (`scripts/summarize_load_test.py`).

## Member 3 (Safhana)

* Assigned area: KV cache, continuous batching, the API gateway and deployment. The work is in the repository's Git history, including the branch `safhana/work`.

## Working practices

* Branches per feature or task, pull requests into `main`.
* Commit messages use a short type prefix (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
* Honest note: some early pull requests were merged by their own authors. From now on every change should be reviewed by a second person before merging.

## Use of AI assistance

An AI assistant (Claude, by Anthropic) was used as a mentor to explain concepts and to help write tests and documentation.
Every team member is expected to be able to explain the code they submit. Delete or edit this section to match your own account of how you worked.
