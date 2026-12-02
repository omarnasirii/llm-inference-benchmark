"""
BenchmarkHarness: orchestrates noise-controlled A/B benchmarking across engines.
"""
import time
import statistics
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from pathlib import Path
import json

from engines.base import EngineBase
from benchmarks.metrics import MetricsCollector
from benchmarks.speculative import SpeculativeDecoder


@dataclass
class BenchmarkConfig:
    model: str
    engine_name: str
    batch_size: int
    input_len: int
    output_len: int
    speculative_method: Optional[str] = None
    draft_verify_ratio: Optional[tuple] = None


@dataclass
class BenchmarkResult:
    config: BenchmarkConfig
    decode_throughput: float  # tok/s
    prefill_throughput: float  # tok/s
    ttft_p50: float  # ms
    ttft_p95: float
    ttft_p99: float
    kv_cache_usage_gb: float
    gpu_memory_peak_gb: float
    power_draw_w: Optional[float] = None
    acceptance_rate: Optional[float] = None  # for speculative
    raw_measurements: List[Dict] = field(default_factory=list)


class BenchmarkHarness:
    def __init__(
        self,
        models: List[str],
        engines: List[EngineBase],
        batch_sizes: List[int],
        input_len: int,
        output_len: int,
        runs: int = 5,
        warmup: int = 2,
        speculative_methods: List[str] = None,
        draft_verify_ratios: List[tuple] = None,
        output_dir: Path = Path("results")
    ):
        self.models = models
        self.engines = {e.name: e for e in engines}
        self.batch_sizes = batch_sizes
        self.input_len = input_len
        self.output_len = output_len
        self.runs = runs
        self.warmup = warmup
        self.speculative_methods = speculative_methods or []
        self.draft_verify_ratios = draft_verify_ratios or [(4, 1)]
        self.output_dir = output_dir
        self.metrics = MetricsCollector()
    
    def _generate_configs(self) -> List[BenchmarkConfig]:
        configs = []
        for model in self.models:
            for engine_name, engine in self.engines.items():
                if not engine.supports_model(model):
                    continue
                for batch_size in self.batch_sizes:
                    # Base config (no speculative)
                    configs.append(BenchmarkConfig(
                        model=model, engine_name=engine_name,
                        batch_size=batch_size, input_len=self.input_len,
                        output_len=self.output_len
                    ))
                    # Speculative configs
                    for method in self.speculative_methods:
                        for ratio in self.draft_verify_ratios:
                            configs.append(BenchmarkConfig(
                                model=model, engine_name=engine_name,
                                batch_size=batch_size, input_len=self.input_len,
                                output_len=self.output_len,
                                speculative_method=method,
                                draft_verify_ratio=ratio
                            ))
        return configs
    
    def _run_single(self, config: BenchmarkConfig, engine: EngineBase) -> BenchmarkResult:
        # Warmup
        for _ in range(self.warmup):
            engine.generate(
                model=config.model,
                batch_size=config.batch_size,
                input_len=config.input_len,
                output_len=config.output_len,
                speculative=config.speculative_method,
                draft_verify_ratio=config.draft_verify_ratio
            )
        
        measurements = []
        for _ in range(self.runs):
            m = engine.generate(
                model=config.model,
                batch_size=config.batch_size,
                input_len=config.input_len,
                output_len=config.output_len,
                speculative=config.speculative_method,
                draft_verify_ratio=config.draft_verify_ratio
            )
            measurements.append(m)
        
        # Outlier rejection (IQR)
        decode_tputs = [m["decode_throughput"] for m in measurements]
        q1, q3 = np.percentile(decode_tputs, [25, 75])
        iqr = q3 - q1
        filtered = [m for m in measurements if q1 - 1.5*iqr <= m["decode_throughput"] <= q3 + 1.5*iqr]
        
        if not filtered:
            filtered = measurements
        
        decode_tputs = [m["decode_throughput"] for m in filtered]
        prefill_tputs = [m["prefill_throughput"] for m in filtered]
        ttfts = [m["ttft_ms"] for m in filtered]
        
        result = BenchmarkResult(
            config=config,
            decode_throughput=statistics.median(decode_tputs),
            prefill_throughput=statistics.median(prefill_tputs),
            ttft_p50=np.percentile(ttfts, 50),
            ttft_p95=np.percentile(ttfts, 95),
            ttft_p99=np.percentile(ttfts, 99),
            kv_cache_usage_gb=statistics.median([m["kv_cache_gb"] for m in filtered]),
            gpu_memory_peak_gb=max(m["gpu_memory_gb"] for m in filtered),
            power_draw_w=statistics.median([m.get("power_w", 0) for m in filtered]) if any("power_w" in m for m in filtered) else None,
            acceptance_rate=statistics.median([m.get("acceptance_rate", 0) for m in filtered]) if config.speculative_method else None,
            raw_measurements=filtered
        )
        return result
    
    def run(self) -> Dict[str, List[BenchmarkResult]]:
        configs = self._generate_configs()
        results_by_model = {model: [] for model in self.models}
        
        for config in configs:
            engine = self.engines[config.engine_name]
            print(f"Running: {config.model} | {config.engine_name} | bs={config.batch_size} | spec={config.speculative_method}")
            result = self._run_single(config, engine)
            results_by_model[config.model].append(result)
        
        return results_by_model