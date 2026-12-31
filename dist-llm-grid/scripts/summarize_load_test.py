"""Turn load-test result files into a ready-to-paste Markdown section for the evaluation report.

Usage (after running load_test.py three times with --out):

    python scripts/summarize_load_test.py docs/load_test_mine_1.json docs/load_test_mine_2.json docs/load_test_mine_3.json \
        --cpu "Intel Core i5-1135G7" --ram-gb 16 --gpu none

The FIRST file is treated as warm-up and left out of the averages. The server-side numbers come from the last file.
"""
import argparse
import json
import os
import platform
import sys
from statistics import mean


def _version(module):
    try:
        return __import__(module).__version__
    except Exception:
        return "not installed"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="result files written by load_test.py --out")
    ap.add_argument("--cpu", default=platform.processor() or "unknown", help="CPU model, for example 'Intel Core i5-1135G7'")
    ap.add_argument("--ram-gb", default="unknown", help="installed RAM in GB")
    ap.add_argument("--gpu", default="none", help="GPU model, or 'none'")
    args = ap.parse_args(argv)

    runs = []
    for path in args.files:
        with open(path, encoding="utf-8") as fh:
            runs.append(json.load(fh))

    total_ok = sum(r.get("succeeded", 0) for r in runs)
    if total_ok == 0:
        print("ERROR: every request failed in these result files, so there is nothing to summarise.\n"
              "Is the app running? Start it with 'python run.py', wait for READY, then run load_test.py again.", file=sys.stderr)
        return 1

    steady = runs[1:] if len(runs) > 1 else runs      # the first run is warm-up when there are several
    last = runs[-1]
    sm = last.get("server_metrics", {})
    if not isinstance(sm, dict):
        print(f"(Server-side metrics were not available: {sm})", file=sys.stderr)
        sm = {}

    def avg(key, sub=None):
        vals = [(r[key][sub] if sub else r[key]) for r in steady]
        return round(mean(vals), 1)

    print("### 3.3 Team laptop run\n")
    print("| Item | Value |\n|---|---|")
    print(f"| Computer | {args.cpu}, {os.cpu_count()} logical cores, {args.ram_gb} GB RAM, GPU: {args.gpu} |")
    print(f"| Operating system | {platform.platform()} |")
    print(f"| Python / PyTorch | {platform.python_version()} / {_version('torch')} |")
    print(f"| Setting | tensor-parallel size 2 (Gloo, CPU), {last['concurrency']} concurrent clients, "
          f"{last['requests']} requests per run |\n")

    print("| Run | Succeeded | Throughput (tokens/s) | TTFT p50 / p95 (ms) | Latency p50 / p95 (ms) |\n|---|---|---|---|---|")
    for i, r in enumerate(runs, start=1):
        tag = " (warm-up, not averaged)" if (len(runs) > 1 and i == 1) else ""
        ttft, lat = r["ttft_ms"], r["latency_ms"]
        print(f"| {i}{tag} | {r['succeeded']} of {r['requests']} | {r['throughput_tok_s']} | "
              f"{ttft['p50']} / {ttft['p95']} | {lat['p50']} / {lat['p95']} |")
    t50, t95 = avg("ttft_ms", "p50"), avg("ttft_ms", "p95")
    l50, l95 = avg("latency_ms", "p50"), avg("latency_ms", "p95")
    print(f"| **Average of the steady runs** | | **{avg('throughput_tok_s')}** | **{t50} / {t95}** | **{l50} / {l95}** |\n")

    if sm:
        print("Server-side view after the last run:\n")
        print("| Metric | Value |\n|---|---|")
        print(f"| Requests finished / failed | {sm['requests']['finished']} / {sm['requests']['failed']} |")
        for label, key in (("Step time", "step_ms"), ("All-reduce time per step", "worker_allreduce_ms"),
                           ("Inter-node overhead", "inter_node_overhead_ms")):
            print(f"| {label} avg / p95 | {sm[key]['avg']:.1f} / {sm[key]['p95']:.1f} ms |")
        print(f"| Average batch size | {sm['avg_batch_size']:.2f} sequences per step |")
        print(f"| KV-cache usage at the end | {sm['kv_cache_usage'] * 100:.1f}% |")
    failed = sum(r["failed"] for r in runs)
    if failed:
        print(f"\nWARNING: {failed} request(s) failed. See the 'errors' field in the result files.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
