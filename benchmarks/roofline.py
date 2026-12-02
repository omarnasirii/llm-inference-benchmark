"""
Theoretical ceiling (roofline) analysis for LLM inference.
"""
from dataclasses import dataclass
from typing import Dict, Optional
import json


# GPU specs (peak FP16 TFLOPS, VRAM bandwidth GB/s)
GPU_SPECS = {
    "A100-40GB": {"flops": 312, "bandwidth": 1555, "vram": 40},
    "A100-80GB": {"flops": 312, "bandwidth": 1935, "vram": 80},
    "H100-80GB": {"flops": 989, "bandwidth": 3350, "vram": 80},
    "H100-80GB-SXM": {"flops": 989, "bandwidth": 3350, "vram": 80},
    "MI300X": {"flops": 1300, "bandwidth": 5300, "vram": 192},
    "M2-Ultra": {"flops": 27, "bandwidth": 800, "vram": 192},  # unified
    "M3-Max": {"flops": 40, "bandwidth": 546, "vram": 128},
}


# Model sizes (params, bytes per param for FP16/INT4)
MODEL_SPECS = {
    "7B": {"params": 7e9, "fp16_bytes": 14e9, "int4_bytes": 3.5e9},
    "13B": {"params": 13e9, "fp16_bytes": 26e9, "int4_bytes": 6.5e9},
    "34B": {"params": 34e9, "fp16_bytes": 68e9, "int4_bytes": 17e9},
    "70B": {"params": 70e9, "fp16_bytes": 140e9, "int4_bytes": 35e9},
}


@dataclass
class RooflineResult:
    model: str
    gpu: str
    quantization: str  # fp16, int4, etc.
    memory_bound_tok_s: float
    compute_bound_tok_s: float
    bottleneck: str  # "memory" or "compute"
    achieved_tok_s: float = 0
    achieved_pct: float = 0


class RooflineAnalyzer:
    def __init__(self, gpu: str = "A100-40GB"):
        self.gpu = gpu
        self.specs = GPU_SPECS.get(gpu, GPU_SPECS["A100-40GB"])
    
    def calculate_ceilings(self, model_size: str, quantization: str = "fp16") -> RooflineResult:
        model = MODEL_SPECS[model_size]
        model_bytes = model["int4_bytes"] if quantization == "int4" else model["fp16_bytes"]
        
        # Memory-bound: bandwidth / (2 * bytes_per_token)  [2 bytes per param for FP16 KV cache]
        # KV cache per token = 2 * num_layers * hidden_size * num_kv_heads * 2 bytes
        # Simplified: ~2 * model_bytes / num_tokens_context
        # For decode: 1 token at a time, so memory traffic = KV cache read/write
        bytes_per_decode_token = model_bytes * 2 / 4096  # approximate
        memory_bound = self.specs["bandwidth"] * 1e9 / bytes_per_decode_token
        
        # Compute-bound: FLOPS / (2 * params * ops_per_token)
        # ~2 FLOPs per param per token for attention + FFN
        flops_per_token = 2 * model["params"] * 2  # 2 for attention, 2 for FFN approx
        compute_bound = self.specs["flops"] * 1e12 / flops_per_token
        
        bottleneck = "memory" if memory_bound < compute_bound else "compute"
        ceiling = min(memory_bound, compute_bound)
        
        return RooflineResult(
            model=model_size,
            gpu=self.gpu,
            quantization=quantization,
            memory_bound_tok_s=memory_bound,
            compute_bound_tok_s=compute_bound,
            bottleneck=bottleneck
        )
    
    def analyze(self, results_by_model: Dict) -> Dict:
        """Analyze benchmark results against roofline ceilings."""
        output = {}
        for model, results in results_by_model.items():
            # Extract model size from name (e.g., "meta-llama/Llama-2-7b-hf" -> "7B")
            model_size = "7B"
            for size in ["70B", "34B", "13B", "7B"]:
                if size.lower() in model.lower():
                    model_size = size
                    break
            
            # Determine quantization from best result
            quantization = "fp16"
            for r in results:
                if "exllama" in r.config.engine_name.lower() or "llamacpp" in r.config.engine_name.lower():
                    quantization = "int4"
                    break
            
            ceiling = self.calculate_ceilings(model_size, quantization)
            
            # Find best achieved throughput
            best = max(r.decode_throughput for r in results)
            ceiling.achieved_tok_s = best
            ceiling.achieved_pct = (best / ceiling.memory_bound_tok_s * 100) if ceiling.bottleneck == "memory" else (best / ceiling.compute_bound_tok_s * 100)
            
            output[model] = {
                "model_size": model_size,
                "quantization": quantization,
                "gpu": self.gpu,
                "memory_bound_tok_s": ceiling.memory_bound_tok_s,
                "compute_bound_tok_s": ceiling.compute_bound_tok_s,
                "bottleneck": ceiling.bottleneck,
                "achieved_tok_s": ceiling.achieved_tok_s,
                "achieved_pct": ceiling.achieved_pct
            }
        return output