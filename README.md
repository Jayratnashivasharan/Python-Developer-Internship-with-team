# Distributed Memory Grid for Real-Time LLM Inference

Internship project, Zaalima Development Pvt. Ltd. (Python Developer Internship).

A distributed LLM inference engine that splits a model's weights across several workers (tensor parallelism),
manages memory with a paged KV cache, batches requests continuously, and streams tokens to a web page in real time.
Built with Python, PyTorch, gRPC, asyncio, FastAPI and WebSockets.

## Start here

| You want to | Go to |
|---|---|
| Run the project | [`dist-llm-grid/README.md`](dist-llm-grid/README.md), section **Quick start** |
| Understand the design | [`dist-llm-grid/docs/ARCHITECTURE.md`](dist-llm-grid/docs/ARCHITECTURE.md) |
| See what was tested | [`dist-llm-grid/docs/TESTING.md`](dist-llm-grid/docs/TESTING.md) |
| See results and limits | [`dist-llm-grid/docs/EVALUATION_REPORT.md`](dist-llm-grid/docs/EVALUATION_REPORT.md), [`LIMITATIONS.md`](dist-llm-grid/docs/LIMITATIONS.md) |
| See who did what | [`dist-llm-grid/docs/TEAM.md`](dist-llm-grid/docs/TEAM.md) |

## Quick start (about 5 minutes)

```powershell
cd dist-llm-grid
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
python -m pip install -r requirements.txt
python run.py                    # then open http://localhost:8000
```

## What is in this repository

| Folder | Contents |
|---|---|
| `dist-llm-grid/` | **This submission.** The distributed inference engine, tests, deployment files and documentation |
| `zaalima-gpu-aligner/` | A **separate, unrelated project** from the same internship programme (a GPU genomic sequence aligner). It is **not part of this submission** and has its own README |

## Honest status

The system **runs and is tested** as a demonstration on one computer: two CPU worker processes share a small random-weight
Llama-style model, and the output matches HuggingFace's Llama implementation. Docker/Swarm/Kubernetes files,
NVIDIA GPU (NCCL) support and multi-machine operation are written but **have not been verified** by the team.
Details: [`dist-llm-grid/docs/LIMITATIONS.md`](dist-llm-grid/docs/LIMITATIONS.md).
