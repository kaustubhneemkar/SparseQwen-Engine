#!/usr/bin/env python3
"""
EdgeLLM Pipeline — Samsung Galaxy M12
Prune → Quantize → Export for Qwen2.5-1.5B

Usage:
  python pipeline/run_pipeline.py                     # defaults
  python pipeline/run_pipeline.py --model Qwen/Qwen2.5-1.5B-Instruct
  python pipeline/run_pipeline.py --dry-run           # load only, no pipeline
"""
import argparse, logging, os, sys, time
from pathlib import Path
import torch
from rich.console import Console
from rich.logging import RichHandler

sys.path.insert(0, os.path.dirname(__file__))
from pruning.wanda import WandaConfig, WandaPruner
from pruning.utils import verify_sparsity, print_sparsity_report
from quantization.w4a8 import W4A8Config, W4A8Quantizer
from quantization.calibration import CalibrationDataLoader
from export.executorch_exporter import ExportConfig, ExecuTorchExporter

console = Console()
logging.basicConfig(level=logging.INFO, format="%(message)s",
                    handlers=[RichHandler(console=console)])
log = logging.getLogger("pipeline")

M12_DEFAULTS = dict(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    output="./artifacts/qwen_w4a8_sparse.pte",
    backend="xnnpack",
    pruning="wanda",
    quant="w4a8",
    sparsity=0.5,
    cal_samples=64,
    seqlen=512,
    max_seq=256,
)

def parse_args():
    p = argparse.ArgumentParser(description="EdgeLLM Pipeline (M12 optimized)")
    p.add_argument("--model",       default=M12_DEFAULTS["model"])
    p.add_argument("--output",      default=M12_DEFAULTS["output"])
    p.add_argument("--backend",     default="xnnpack", choices=["xnnpack"])
    p.add_argument("--pruning",     default="wanda",   choices=["wanda", "none"])
    p.add_argument("--quant",       default="w4a8",    choices=["w4a8", "none"])
    p.add_argument("--sparsity",    type=float, default=0.5)
    p.add_argument("--cal-samples", type=int,   default=64)
    p.add_argument("--seqlen",      type=int,   default=512)
    p.add_argument("--max-seq",     type=int,   default=256)
    p.add_argument("--hf-token",    default=os.environ.get("HF_TOKEN"))
    p.add_argument("--skip-eval",   action="store_true")
    p.add_argument("--dry-run",     action="store_true")
    return p.parse_args()

def eval_ppl(model, tokenizer, device, n=30) -> float:
    try:
        from datasets import load_dataset
        import math
        data = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        texts = [t for t in data["text"] if len(t.strip()) > 100][:n]
        model.eval(); nll = toks = 0
        with torch.no_grad():
            for t in texts:
                ids = tokenizer.encode(t, return_tensors="pt").to(device)[:, :256]
                if ids.shape[1] < 5: continue
                loss = model(ids, labels=ids).loss.item()
                nll += loss * ids.shape[1]; toks += ids.shape[1]
        return math.exp(nll / toks) if toks else float("nan")
    except Exception as e:
        log.warning(f"PPL eval failed: {e}"); return float("nan")

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    console.rule("[bold cyan]EdgeLLM Pipeline — Samsung Galaxy M12")
    console.print(f"  Model  : [bold]{args.model}[/bold]")
    console.print(f"  Device : [bold]{device}[/bold]  "
                  f"({'GPU' if device == 'cuda' else 'CPU — will be slow, ~2 hrs'})")
    console.print()

    t0 = time.time()

    # ── 1. Load ────────────────────────────────────────────────────────
    console.rule("1/4  Load Model")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=args.hf_token)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16,
        device_map="cpu", low_cpu_mem_usage=True, token=args.hf_token)

    params = sum(p.numel() for p in model.parameters()) / 1e9
    log.info(f"Loaded: {params:.2f}B params")

    if args.dry_run:
        console.print("[yellow]Dry run — exiting after load.[/yellow]"); return

    # Baseline PPL
    base_ppl = float("nan")
    if not args.skip_eval:
        console.rule("Baseline PPL")
        base_ppl = eval_ppl(model.to(device), tokenizer, device)
        log.info(f"Baseline PPL: {base_ppl:.2f}")
        model.cpu(); torch.cuda.empty_cache()

    # ── 2. Calibration data ────────────────────────────────────────────
    cal = CalibrationDataLoader(tokenizer, "wikitext2", args.cal_samples, args.seqlen)

    # ── 3. Prune ───────────────────────────────────────────────────────
    console.rule("2/4  Wanda 2:4 Pruning")
    if args.pruning == "wanda":
        cfg = WandaConfig(sparsity_ratio=args.sparsity, calibration_samples=args.cal_samples,
                          seqlen=args.seqlen)
        WandaPruner(cfg).prune(model, iter(cal), device=device)
        verify_sparsity(model, args.sparsity)
        print_sparsity_report(model)

        if not args.skip_eval:
            p_ppl = eval_ppl(model.to(device), tokenizer, device)
            log.info(f"Post-prune PPL: {p_ppl:.2f}  (Δ={p_ppl - base_ppl:+.2f})")
            model.cpu(); torch.cuda.empty_cache()

    # ── 4. Quantize ────────────────────────────────────────────────────
    console.rule("3/4  W4A8 Quantization")
    if args.quant == "w4a8":
        qcfg = W4A8Config(weight_group_size=64)
        W4A8Quantizer(qcfg).quantize(model)

        if not args.skip_eval:
            q_ppl = eval_ppl(model.to(device), tokenizer, device)
            log.info(f"Post-quant PPL: {q_ppl:.2f}  (Δ={q_ppl - base_ppl:+.2f})")
            model.cpu()

    # ── 5. Export ──────────────────────────────────────────────────────
    console.rule("4/4  ExecuTorch Export")
    out = Path(args.output)
    ecfg = ExportConfig(backend="xnnpack", max_seq_length=args.max_seq,
                        output_dir=str(out.parent), model_filename=out.name)
    ExecuTorchExporter(ecfg).export(model, tokenizer)

    console.rule(f"[green]Done in {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
