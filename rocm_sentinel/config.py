import os
import torch
from dataclasses import dataclass

@dataclass
class HardwareConfig:
    device: str
    device_name: str
    is_rocm: bool
    fp16_enabled: bool
    bf16_enabled: bool
    total_memory_gb: float

def get_hardware_config() -> HardwareConfig:
    """Inspect and configure compute backend, detecting AMD ROCm / HIP acceleration."""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        # In PyTorch ROCm builds, torch.version.hip is set or torch.cuda represents AMD HIP
        has_hip = hasattr(torch.version, "hip") and torch.version.hip is not None
        is_amd = "AMD" in device_name or "Radeon" in device_name or "Instinct" in device_name or has_hip

        props = torch.cuda.get_device_properties(0)
        total_mem = props.total_memory / (1024 ** 3)
        return HardwareConfig(
            device="cuda:0",
            device_name=device_name,
            is_rocm=is_amd,
            fp16_enabled=True,
            bf16_enabled=torch.cuda.is_bf16_supported() if hasattr(torch.cuda, "is_bf16_supported") else False,
            total_memory_gb=round(total_mem, 2)
        )
    return HardwareConfig(
        device="cpu",
        device_name="Host CPU",
        is_rocm=False,
        fp16_enabled=False,
        bf16_enabled=False,
        total_memory_gb=0.0
    )
