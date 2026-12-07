# Windows setup notes (VS Code + PowerShell)

## Run the project locally
1. Open a terminal in the `dist-llm-grid` folder.
2. Activate the virtual environment and check that `(venv)` appears in the prompt.
3. Install PyTorch (CPU build) inside the venv:
   `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`
4. Install the other packages: `python -m pip install -r requirements.txt`
5. Start the app: `python run.py`, then open http://localhost:8000

## Problems we hit
- `requirements.txt` not found: the terminal was in the wrong folder. Use `cd` into `dist-llm-grid` first.
- `WinError 126` when importing torch: it was installed in the global Python, not the venv. Install it inside the active venv.
- Use `python -m pip` so packages always go into the active Python.

## First test result (laptop CPU, demo model)
- Cluster: TP x 2, tiny-llama (random weights, so the text is gibberish by design)
- TTFT: 134.2 ms
- Throughput: 40.4 tokens/s for a 64-token response