"""
Metrics collection and report generation.
"""
import statistics
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Any
from pathlib import Path
import json


@dataclass
class AggregatedMetrics:
    model: str
    engine: str
    batch_size: int
    decode_throughput_median: float
    decode_throughput_mean: float
    decode_throughput_stdev: float
    prefill_throughput_median: float
    ttft_p50: float
    ttft_p95: float
    ttft_p99: float
    kv_cache_gb: float
    gpu_memory_gb: float
    acceptance_rate: float = None


def generate_report(results_by_model: Dict, roofline_results: Dict, output_path: Path):
    """Generate markdown report with tables and plots."""
    lines = []
    lines.append("# LLM Inference Benchmark Report")
    lines.append(f"\nGenerated: {__import__('datetime').datetime.now().isoformat()}")
    lines.append("\n## Summary")
    
    for model, results in results_by_model.items():
        lines.append(f"\n### {model}")
        lines.append("\n| Engine | Batch | Decode tok/s | Prefill tok/s | TTFT p50 (ms) | TTFT p95 (ms) | KV Cache (GB) | GPU Mem (GB) |")
        lines.append("|--------|-------|--------------|---------------|---------------|---------------|---------------|--------------|")
        
        for r in results:
            spec_str = f" + {r.config.speculative_method} ({r.config.draft_verify_ratio[0]}:{r.config.draft_verify_ratio[1]})" if r.config.speculative_method else ""
            engine_name = f"{r.config.engine_name}{spec_str}"
            lines.append(f"| {engine_name} | {r.config.batch_size} | {r.decode_throughput:.0f} | {r.prefill_throughput:.0f} | {r.ttft_p50:.1f} | {r.ttft_p95:.1f} | {r.kv_cache_usage_gb:.2f} | {r.gpu_memory_peak_gb:.2f} |")
        
        # Roofline comparison
        if model in roofline_results:
            rl = roofline_results[model]
            lines.append(f"\n**Roofline Analysis ({model})**")
            lines.append(f"- Memory-bound ceiling: {rl['memory_bound_tok_s']:.0f} tok/s")
            lines.append(f"- Compute-bound ceiling: {rl['compute_bound_tok_s']:.0f} tok/s")
            lines.append(f"- Achieved % of ceiling: {rl['achieved_pct']:.1f}%")
    
    output_path.write_text("\n".join(lines))


def collect_raw_json(results_by_model: Dict, output_path: Path):
    """Export raw measurements as JSON for further analysis."""
    data = {}
    for model, results in results_by_model.items():
        data[model] = []
        for r in results:
            data[model].append({
                "engine": r.config.engine_name,
                "batch_size": r.config.batch_size,
                "speculative": r.config.speculative_method,
                "draft_verify_ratio": r.config.draft_verify_ratio,
                "decode_throughput": r.decode_throughput,
                "prefill_throughput": r.prefill_throughput,
                "ttft_p50": r.ttft_p50,
                "ttft_p95": r.ttft_p95,
                "ttft_p99": r.ttft_p99,
                "kv_cache_gb": r.kv_cache_usage_gb,
                "gpu_memory_gb": r.gpu_memory_peak_gb,
                "acceptance_rate": r.acceptance_rate,
                "raw": r.raw_measurements
            })
    output_path.write_text(json.dumps(data, indent=2))