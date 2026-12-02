"""
Base engine interface and implementations.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import time


@dataclass
class GenerationResult:
    decode_throughput: float  # tok/s
    prefill_throughput: float  # tok/s
    ttft_ms: float
    kv_cache_gb: float
    gpu_memory_gb: float
    power_w: Optional[float] = None
    acceptance_rate: Optional[float] = None


class EngineBase(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass
    
    @abstractmethod
    def supports_model(self, model: str) -> bool:
        pass
    
    @abstractmethod
    def generate(
        self,
        model: str,
        batch_size: int,
        input_len: int,
        output_len: int,
        speculative: Optional[str] = None,
        draft_verify_ratio: Optional[tuple] = None
    ) -> Dict[str, Any]:
        pass
    
    def _measure_generation(self, fn, *args, **kwargs) -> Dict[str, Any]:
        """Wrapper to measure throughput and latency."""
        # Prefill phase
        start = time.perf_counter()
        fn(*args, **kwargs, phase="prefill")
        prefill_time = time.perf_counter() - start
        
        # Decode phase
        start = time.perf_counter()
        output = fn(*args, **kwargs, phase="decode")
        decode_time = time.perf_counter() - start
        
        return {
            "prefill_time": prefill_time,
            "decode_time": decode_time,
            "output": output
        }


class VLLMEngine(EngineBase):
    name = "vllm"
    
    def __init__(self):
        self._llm = None
        self._model_loaded = None
    
    def supports_model(self, model: str) -> bool:
        return True  # vLLM supports most HF models
    
    def _load_model(self, model: str):
        if self._model_loaded != model:
            from vllm import LLM, SamplingParams
            self._llm = LLM(model=model, trust_remote_code=True, gpu_memory_utilization=0.9)
            self._model_loaded = model
    
    def generate(
        self,
        model: str,
        batch_size: int,
        input_len: int,
        output_len: int,
        speculative: Optional[str] = None,
        draft_verify_ratio: Optional[tuple] = None
    ) -> Dict[str, Any]:
        self._load_model(model)
        
        from vllm import SamplingParams
        prompts = ["x" * input_len] * batch_size
        sampling_params = SamplingParams(
            temperature=0,
            max_tokens=output_len,
            ignore_eos=True
        )
        
        # Prefill measurement
        import time
        start = time.perf_counter()
        _ = self._llm.generate(prompts[:1], sampling_params)  # single for prefill
        prefill_time = time.perf_counter() - start
        
        # Decode measurement
        start = time.perf_counter()
        outputs = self._llm.generate(prompts, sampling_params)
        decode_time = time.perf_counter() - start
        
        total_tokens = batch_size * output_len
        return {
            "decode_throughput": total_tokens / decode_time,
            "prefill_throughput": input_len / prefill_time,
            "ttft_ms": prefill_time * 1000,
            "kv_cache_gb": 0.0,  # would need vLLM internal metrics
            "gpu_memory_gb": 0.0
        }


class SGLangEngine(EngineBase):
    name = "sglang"
    
    def __init__(self):
        self._runtime = None
        self._model_loaded = None
    
    def supports_model(self, model: str) -> bool:
        return True
    
    def _load_model(self, model: str):
        if self._model_loaded != model:
            import sglang as sgl
            self._runtime = sgl.Runtime(model_path=model, trust_remote_code=True)
            self._model_loaded = model
    
    def generate(
        self,
        model: str,
        batch_size: int,
        input_len: int,
        output_len: int,
        speculative: Optional[str] = None,
        draft_verify_ratio: Optional[tuple] = None
    ) -> Dict[str, Any]:
        self._load_model(model)
        
        prompts = ["x" * input_len] * batch_size
        
        import time
        start = time.perf_counter()
        _ = self._runtime.generate(prompts[:1], max_new_tokens=output_len, temperature=0)
        prefill_time = time.perf_counter() - start
        
        start = time.perf_counter()
        outputs = self._runtime.generate(prompts, max_new_tokens=output_len, temperature=0)
        decode_time = time.perf_counter() - start
        
        total_tokens = batch_size * output_len
        return {
            "decode_throughput": total_tokens / decode_time,
            "prefill_throughput": input_len / prefill_time,
            "ttft_ms": prefill_time * 1000,
            "kv_cache_gb": 0.0,
            "gpu_memory_gb": 0.0
        }


class LlamaCppEngine(EngineBase):
    name = "llamacpp"
    
    def __init__(self):
        self._llm = None
        self._model_loaded = None
    
    def supports_model(self, model: str) -> bool:
        # llama.cpp needs GGUF models
        return True
    
    def _load_model(self, model: str):
        if self._model_loaded != model:
            from llama_cpp import Llama
            # In practice, would map HF model to GGUF path
            gguf_path = model.replace("/", "-") + "-Q4_K_M.gguf"
            self._llm = Llama(model_path=gguf_path, n_gpu_layers=-1, n_ctx=4096)
            self._model_loaded = model
    
    def generate(
        self,
        model: str,
        batch_size: int,
        input_len: int,
        output_len: int,
        speculative: Optional[str] = None,
        draft_verify_ratio: Optional[tuple] = None
    ) -> Dict[str, Any]:
        self._load_model(model)
        
        prompt = "x" * input_len
        
        import time
        # Prefill
        start = time.perf_counter()
        _ = self._llm(prompt, max_tokens=output_len, temperature=0)
        prefill_time = time.perf_counter() - start
        
        # Decode (batch via multiple calls)
        start = time.perf_counter()
        for _ in range(batch_size):
            _ = self._llm(prompt, max_tokens=output_len, temperature=0)
        decode_time = time.perf_counter() - start
        
        total_tokens = batch_size * output_len
        return {
            "decode_throughput": total_tokens / decode_time,
            "prefill_throughput": input_len / prefill_time,
            "ttft_ms": prefill_time * 1000,
            "kv_cache_gb": 0.0,
            "gpu_memory_gb": 0.0
        }


class ExLlamaEngine(EngineBase):
    name = "exllama"
    
    def __init__(self):
        self._model = None
        self._model_loaded = None
    
    def supports_model(self, model: str) -> bool:
        return "exl2" in model.lower() or "exllama" in model.lower()
    
    def _load_model(self, model: str):
        if self._model_loaded != model:
            # ExLlamaV2 loading
            pass
    
    def generate(self, model: str, batch_size: int, input_len: int, output_len: int,
                 speculative: Optional[str] = None, draft_verify_ratio: Optional[tuple] = None) -> Dict[str, Any]:
        # Placeholder - ExLlamaV2 API differs
        return {
            "decode_throughput": 0,
            "prefill_throughput": 0,
            "ttft_ms": 0,
            "kv_cache_gb": 0,
            "gpu_memory_gb": 0
        }


class MLXEngine(EngineBase):
    name = "mlx"
    
    def __init__(self):
        self._model = None
        self._model_loaded = None
    
    def supports_model(self, model: str) -> bool:
        return True  # MLX supports converted models
    
    def _load_model(self, model: str):
        if self._model_loaded != model:
            import mlx_lm
            self._model, self._tokenizer = mlx_lm.load(model)
            self._model_loaded = model
    
    def generate(self, model: str, batch_size: int, input_len: int, output_len: int,
                 speculative: Optional[str] = None, draft_verify_ratio: Optional[tuple] = None) -> Dict[str, Any]:
        import mlx_lm
        import time
        
        prompt = "x" * input_len
        
        start = time.perf_counter()
        _ = mlx_lm.generate(self._model, self._tokenizer, prompt=prompt, max_tokens=output_len, temp=0)
        prefill_time = time.perf_counter() - start
        
        start = time.perf_counter()
        for _ in range(batch_size):
            _ = mlx_lm.generate(self._model, self._tokenizer, prompt=prompt, max_tokens=output_len, temp=0)
        decode_time = time.perf_counter() - start
        
        total_tokens = batch_size * output_len
        return {
            "decode_throughput": total_tokens / decode_time,
            "prefill_throughput": input_len / prefill_time,
            "ttft_ms": prefill_time * 1000,
            "kv_cache_gb": 0.0,
            "gpu_memory_gb": 0.0
        }


# Engine registry
_ENGINES = {
    "vllm": VLLMEngine,
    "sglang": SGLangEngine,
    "llamacpp": LlamaCppEngine,
    "exllama": ExLlamaEngine,
    "mlx": MLXEngine,
}


def get_engine(name: str) -> EngineBase:
    if name not in _ENGINES:
        raise ValueError(f"Unknown engine: {name}. Available: {list(_ENGINES.keys())}")
    return _ENGINES[name]()


def list_engines() -> List[str]:
    return list(_ENGINES.keys())