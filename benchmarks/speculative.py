"""
Speculative decoding wrappers for EAGLE and MTP draft models.
"""
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class SpeculativeConfig:
    method: str  # "eagle" or "mtp"
    draft_model: str
    target_model: str
    draft_verify_ratio: Tuple[int, int]  # (draft_tokens, verify_tokens)
    max_draft_tokens: int = 64


class SpeculativeDecoder:
    """Wrapper for speculative decoding across engines."""
    
    SUPPORTED_METHODS = ["eagle", "mtp"]
    
    def __init__(self, config: SpeculativeConfig):
        if config.method not in self.SUPPORTED_METHODS:
            raise ValueError(f"Unsupported method: {config.method}")
        self.config = config
    
    def get_draft_model_path(self) -> str:
        """Map method + target model to draft model."""
        draft_map = {
            "eagle": {
                "7B": "yuhuili/EAGLE-LLaMA2-7B",
                "13B": "yuhuili/EAGLE-LLaMA2-13B",
                "70B": "yuhuili/EAGLE-LLaMA2-70B",
            },
            "mtp": {
                "7B": "mediatek/MTP-LLaMA2-7B",
                "13B": "mediatek/MTP-LLaMA2-13B",
                "70B": "mediatek/MTP-LLaMA2-70B",
            }
        }
        target_size = "7B"
        for size in ["70B", "13B", "7B"]:
            if size in self.config.target_model:
                target_size = size
                break
        return draft_map[self.config.method].get(target_size, self.config.draft_model)
    
    def estimate_theoretical_speedup(self) -> float:
        """Theoretical max speedup = (draft + verify) / verify = 1 + draft/verify"""
        d, v = self.config.draft_verify_ratio
        return 1 + d / v
    
    def estimate_acceptance_rate(self) -> float:
        """Rough heuristic: larger draft ratio = lower acceptance"""
        d, v = self.config.draft_verify_ratio
        base = 0.9 if self.config.method == "eagle" else 0.85
        penalty = 0.02 * (d / v)
        return max(0.5, base - penalty)


def create_speculative_config(method: str, target_model: str, ratio: Tuple[int, int]) -> SpeculativeConfig:
    return SpeculativeConfig(
        method=method,
        draft_model="",
        target_model=target_model,
        draft_verify_ratio=ratio
    )