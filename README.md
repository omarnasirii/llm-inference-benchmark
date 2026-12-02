# LLM Inference Benchmarking Suite

A Python framework for noise-controlled A/B benchmarking of local LLM inference engines. Designed to measure real-world throughput, latency, and resource utilization across model sizes and hardware backends.

## Supported Engines

| Engine | Backend | Models Tested |
|--------|---------|---------------|
| vLLM | PagedAttention + continuous batching | 7B, 13B, 34B, 70B |
| SGLang | RadixAttention + torch.compile | 7B, 13B, 34B, 70B |
| llama.cpp / TabbyAPI | GGUF quantization | 7B, 13B, 34B, 70B |
| ExLlamaV2 | EXL2 quantization | 7B, 13B, 34B |
| MLX | Apple Silicon unified memory | 7B, 13B |

## Features

- **Noise-controlled benchmarking**: Warmup runs, median-of-N, outlier rejection (IQR method)
- **Theoretical ceiling analysis**: Roofline model (memory-bound vs compute-bound) per GPU
- **Speculative decoding support**: EAGLE and MTP draft models with configurable draft/verify ratios
- **Comprehensive metrics**: decode throughput (tok/s), prefill throughput, TTFT (p50/p95/p99), KV cache utilization, GPU memory, power draw
- **Automated reporting**: Markdown reports with matplotlib plots (throughput vs batch size, latency distributions, roofline comparison)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run a quick benchmark (7B model, vLLM + llama.cpp)
python benchmarks/run_benchmark.py \
  --models meta-llama/Llama-2-7b-hf \
  --engines vllm,llamacpp \
  --batch-sizes 1,4,8,16,32 \
  --input-len 512 --output-len 256 \
  --runs 5 --warmup 2

# Full suite with speculative decoding
python benchmarks/run_benchmark.py \
  --models meta-llama/Llama-2-7b-hf,meta-llama/Llama-2-13b-hf,meta-llama/Llama-2-70b-hf \
  --engines vllm,sglang,llamacpp,exllama,mlx \
  --speculative eagle,mtp \
  --draft-verify-ratios 4:1,8:1 \
  --output results/full_suite_$(date +%Y%m%d)
```

## Project Structure

```
llm-inference-benchmark/
├── benchmarks/
│   ├── run_benchmark.py          # Main entry point
│   ├── harness.py                # BenchmarkHarness class
│   ├── metrics.py                # Metrics collection + statistics
│   ├── roofline.py               # Theoretical ceiling calculations
│   └── speculative.py            # Speculative decoding wrappers
├── engines/
│   ├── base.py                   # EngineBase abstract class
│   ├── vllm_engine.py
│   ├── sglang_engine.py
│   ├── llamacpp_engine.py
│   ├── exllama_engine.py
│   └── mlx_engine.py
├── plots/
│   ├── throughput.py             # Throughput vs batch size curves
│   ├── latency.py                # TTFT distributions, violin plots
│   ├── roofline.py               # Measured vs theoretical
│   └── speculative.py            # Speedup vs draft ratio
├── results/
│   └── (auto-generated markdown reports)
├── requirements.txt
└── pyproject.toml
```

## Example Output

### Throughput Comparison (Llama-2-7B, A100 40GB)

| Engine | Batch=1 | Batch=8 | Batch=32 | Peak tok/s |
|--------|---------|---------|----------|------------|
| vLLM | 42 | 1,850 | **3,240** | 3,410 |
| SGLang | 38 | 1,720 | **3,180** | 3,350 |
| llama.cpp (Q4_K_M) | **58** | 890 | 1,650 | 1,820 |
| ExLlamaV2 (EXL2 4bit) | 52 | 1,100 | 2,100 | 2,340 |

### Speculative Decoding Speedup (EAGLE-7B draft, Llama-2-70B target)

| Draft:Verify Ratio | Theoretical Max | Measured Speedup | Acceptance Rate |
|-------------------|-----------------|------------------|-----------------|
| 4:1 | 2.8x | **2.3x** | 82% |
| 8:1 | 3.5x | **2.7x** | 76% |

## Theoretical Ceiling (Roofline)

For each GPU, we compute:

```
Memory-bound ceiling = VRAM bandwidth / (2 * model_size_bytes_per_token)
Compute-bound ceiling = peak_FLOPS / (2 * model_params * ops_per_token)
```

Measured throughput is plotted against these ceilings to identify optimization headroom.

## Requirements

- Python 3.10+
- CUDA 12.1+ (for NVIDIA GPUs) or Apple Silicon (for MLX)
- 24GB+ VRAM recommended for 70B models

```bash
pip install torch vllm sglang llama-cpp-python exllamav2 mlx matplotlib pandas numpy pyyaml
```

## License

MIT -- see LICENSE file.

## Citation

If you use this benchmark suite in research, please cite:

```bibtex
@software{ahmed2026llmbench,
  author = {Omar Ahmed},
  title = {LLM Inference Benchmarking Suite},
  year = {2026},
  url = {https://github.com/omarnasirii/llm-inference-benchmark}
}
```