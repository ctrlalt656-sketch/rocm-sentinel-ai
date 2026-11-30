import torch
from contextlib import nullcontext
from typing import Any
from .config import get_hardware_config

class ROCmAccelerator:
    """AMD ROCm / HIP compute pipeline manager."""

    def __init__(self):
        self.config = get_hardware_config()
        self.device = torch.device(self.config.device)
        self._setup_backend()

    def _setup_backend(self):
        if self.config.is_rocm:
            # Optimize PyTorch HIP allocator cache settings
            if hasattr(torch.cuda, "empty_cache"):
                torch.cuda.empty_cache()

    def get_autocast_context(self):
        """Return mixed precision context manager (FP16/BF16) for accelerated inference."""
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if self.config.bf16_enabled else torch.float16
            return torch.amp.autocast(device_type="cuda", dtype=dtype)
        return nullcontext()

    def to_device(self, tensor_or_module: Any) -> Any:
        """Transfer tensor or module to the optimal compute device."""
        return tensor_or_module.to(self.device)

    def synchronize(self):
        """Explicit stream barrier for accurate benchmark timing on ROCm."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
