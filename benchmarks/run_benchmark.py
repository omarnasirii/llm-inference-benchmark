#!/usr/bin/env python3
"""
Main benchmark entry point.
Runs noise-controlled A/B benchmarks across engines and models.
"""
import argparse
import yaml
from pathlib import Path
from benchmarks.harness import BenchmarkHarness
from benchmarks.metrics import MetricsCollector
from benchmarks.roofline import RooflineAnalyzer
from engines import get_engine

def parse_args():
    p = argparse.ArgumentParser(description="LLM Inference Benchmark Suite")
    p.add_argument("--models", required=True, help="Comma-separated HF model IDs")
    p.add_argument("--engines", required=True, help="Comma-separated engine names")
    p.add_argument("--batch-sizes", default="1,4,8,16,32", help="Comma-separated batch sizes")
    p.add_argument("--input-len", type=int, default=512)
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--runs", type=int, default=5, help="Benchmark runs per config")
    p.add_argument("--warmup", type=int, default=2, help="Warmup runs (discarded)")
    p.add_argument("--speculative", default="", help="Comma-separated: eagle,mtp")
    p.add_argument("--draft-verify-ratios", default="4:1", help="Comma-separated ratios")
    p.add_argument("--output", default="results/benchmark", help="Output directory prefix")
    p.add_argument("--config", help="YAML config file (overrides CLI)")
    return p.parse_args()

def main():
    args = parse_args()
    
    models = [m.strip() for m in args.models.split(",")]
    engines = [e.strip() for e in args.engines.split(",")]
    batch_sizes = [int(b) for b in args.batch_sizes.split(",")]
    speculative = [s.strip() for s in args.speculative.split(",")] if args.speculative else []
    draft_ratios = [tuple(map(int, r.split(":"))) for r in args.draft_verify_ratios.split(",")]
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    harness = BenchmarkHarness(
        models=models,
        engines=[get_engine(e) for e in engines],
        batch_sizes=batch_sizes,
        input_len=args.input_len,
        output_len=args.output_len,
        runs=args.runs,
        warmup=args.warmup,
        speculative_methods=speculative,
        draft_verify_ratios=draft_ratios,
        output_dir=output_dir
    )
    
    results = harness.run()
    
    # Generate roofline analysis
    roofline = RooflineAnalyzer()
    roofline_results = roofline.analyze(results)
    
    # Export markdown report
    from benchmarks.metrics import generate_report
    generate_report(results, roofline_results, output_dir / "report.md")
    
    print(f"Benchmark complete. Report: {output_dir / 'report.md'}")

if __name__ == "__main__":
    main()