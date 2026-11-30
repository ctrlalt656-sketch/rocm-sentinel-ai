from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from .engine import SentinelInferenceEngine
from .config import get_hardware_config

app = FastAPI(
    title="ROCm-Sentinel AI API",
    description="High-Throughput Deep Learning Cybersecurity Threat Engine with AMD ROCm / HIP Acceleration",
    version="0.1.0"
)

engine = SentinelInferenceEngine()

class PayloadScanRequest(BaseModel):
    payload: str = Field(..., example="SELECT * FROM users WHERE id = '1' OR '1'='1'")

class HardwareInfoResponse(BaseModel):
    device: str
    device_name: str
    is_rocm: bool
    fp16_enabled: bool
    bf16_enabled: bool
    total_memory_gb: float

@app.get("/health")
def health_check():
    return {"status": "online", "service": "rocm-sentinel-ai"}

@app.get("/hardware/rocm-telemetry", response_model=HardwareInfoResponse)
def get_hardware_telemetry():
    """Retrieve compute backend hardware info, detecting ROCm / HIP status."""
    return get_hardware_config()

@app.post("/scan/payload")
def scan_payload(req: PayloadScanRequest):
    """Scan string payload for injection, traversal, or SSRF attacks."""
    if not req.payload:
        raise HTTPException(status_code=400, detail="Empty payload provided.")
    return engine.inspect_payload(req.payload)
