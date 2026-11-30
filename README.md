# ROCm-Sentinel: Deep Learning Cyber Threat Detection Engine

ROCm-Sentinel is an AI-powered threat detection framework engineered for high-throughput security telemetry and payload inspection, accelerated by AMD ROCm and PyTorch HIP.

## Overview
Traditional pattern matching struggles against obfuscated exploit strings and polymorphic binary payloads. ROCm-Sentinel leverages modern deep neural architectures running on AMD Instinct and Radeon GPUs to deliver microsecond-latency threat scoring.

### Key Capabilities
- **Neural Web Payload Analyzer**: BiLSTM combined with Multi-Head Self-Attention to classify web attacks (SQLi, XSS, SSRF, Command Injection, Path Traversal) with high precision.
- **Byte-Level Binary Inspector**: 1D Convolutional Neural Network designed to inspect raw executable buffers and shellcode fragments.
- **AMD ROCm / HIP Native Acceleration**: Automated device discovery, memory cache tuning, and mixed-precision (FP16/BF16) execution pipelines.
- **Async Threat API**: Built-in FastAPI service for high-concurrency ingestion and edge deployment.

## Architecture
```
                         +-----------------------------+
                         |      Incoming Traffic       |
                         |   (HTTP / Payloads / Bytes) |
                         +--------------+--------------+
                                        |
                                        v
                         +-----------------------------+
                         |   ROCm Sentinel Pipeline    |
                         |   - ASCII Byte Tokenizer    |
                         |   - Dynamic Batch Scheduler |
                         +--------------+--------------+
                                        |
                       +----------------+----------------+
                       |                                 |
                       v                                 v
        +-----------------------------+   +-----------------------------+
        |   Multi-Head Self-Attention |   |    1D Conv Binary Scanner   |
        |      Payload Classifier     |   |     Shellcode Inspector     |
        +--------------+--------------+   +--------------+--------------+
                       |                                 |
                       +----------------+----------------+
                                        |
                                        v
                         +-----------------------------+
                         |      AMD ROCm / HIP GPU     |
                         |  (Instinct / Radeon / APU)  |
                         |    FP16 / BF16 Execution    |
                         +--------------+--------------+
                                        |
                                        v
                         +-----------------------------+
                         |   Threat Score & Telemetry  |
                         +-----------------------------+
```

## Hardware Acceleration on AMD ROCm
ROCm-Sentinel automatically detects available AMD HIP devices via PyTorch and configures optimal execution streams:
```python
from rocm_sentinel.config import get_hardware_config

config = get_hardware_config()
print(f"Device: {config.device_name} | ROCm Active: {config.is_rocm}")
```

## Quick Start

### Installation
```bash
git clone https://github.com/ctrlalt656-sketch/rocm-sentinel-ai.git
cd rocm-sentinel-ai
pip install -r requirements.txt
pip install -e .
```

### Running the Live Threat Analysis Demo
```bash
python demo.py
```

### Benchmarking Throughput
Run the benchmark suite to evaluate queries-per-second (QPS) across various batch sizes:
```bash
python benchmark.py
```

### Launching the REST API Service
```bash
rocm-sentinel serve --host 0.0.0.0 --port 8000
```

## API Usage
Endpoint: `POST /scan/payload`
```json
{
  "payload": "UNION SELECT null, username, password_hash FROM auth_users WHERE '1'='1"
}
```
Response:
```json
{
  "threat_detected": true,
  "classification": "sqli",
  "confidence_score": 0.9842,
  "device": "AMD Radeon / Instinct Accelerator",
  "rocm_accelerated": true
}
```

## Docker Deployment
```bash
docker compose up -d
```

## License
MIT License. Created by ctrlalt656-sketch.
