#!/usr/bin/env python3
"""Quick benchmark via ADB — measures TTFT + throughput on M12."""
import argparse, subprocess, json, sys
from statistics import mean, median

PROMPTS = [
    "What is 2 + 2?",
    "Write a Python hello world program.",
    "Explain machine learning in one sentence.",
    "What is the capital of India?",
    "List 3 fruits.",
]

def run(device, prompts):
    results = []
    for i, p in enumerate(prompts):
        print(f"[{i+1}/{len(prompts)}] {p[:40]}...", end=" ", flush=True)
        cmd = ["adb","-s",device,"shell",
               f'/data/local/tmp/edge_llm/edge_llm_cli --prompt "{p}" --json']
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        try:
            d = json.loads(r.stdout.strip().split('\n')[-1])
            results.append(d)
            print(f"TTFT={d['prefill_ms']:.0f}ms  {d['tokens_per_sec']:.1f}t/s")
        except: print(f"FAIL: {r.stderr[:60]}")
    return results

def summary(results):
    if not results: return
    ttfts = [r['prefill_ms']   for r in results]
    tpss  = [r['tokens_per_sec'] for r in results]
    print(f"\n── M12 Benchmark ──")
    print(f"TTFT  mean={mean(ttfts):.0f}ms  median={median(ttfts):.0f}ms  {'✅' if mean(ttfts)<2000 else '❌'} (<2s target)")
    print(f"Speed mean={mean(tpss):.1f}t/s  {'✅' if mean(tpss)>5 else '❌'} (>5t/s target)")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", required=True)
    p.add_argument("--prompts", type=int, default=5)
    args = p.parse_args()
    results = run(args.device, PROMPTS[:args.prompts])
    summary(results)
