#!/usr/bin/env python3
"""
AMD ROCm / PyTorch HIP Throughput & Latency Benchmark Suite
Tests Deep Learning payload classification across different batch sizes and precision modes.
"""

import time
import torch
from rocm_sentinel.accelerator import ROCmAccelerator
from rocm_sentinel.models.payload_detector import PayloadAttentionClassifier

def run_benchmark(batch_sizes=[1, 16, 64, 256], num_batches=100):
    accelerator = ROCmAccelerator()
    model = accelerator.to_device(PayloadAttentionClassifier())
    model.eval()

    print("=" * 65)
    print(" ROCm-Sentinel: Inference Benchmark Report")
    print(f" Device: {accelerator.config.device_name}")
    print(f" ROCm / HIP Active: {accelerator.config.is_rocm}")
    print(f" FP16 / BF16 Enabled: {accelerator.config.fp16_enabled or accelerator.config.bf16_enabled}")
    print("=" * 65)
    print(f"{'Batch Size':<12} | {'Avg Latency (ms)':<18} | {'Throughput (qps)':<18}")
    print("-" * 65)

    seq_len = 128

    for bsz in batch_sizes:
        dummy_input = torch.randint(1, 255, (bsz, seq_len), dtype=torch.long)
        dummy_input = accelerator.to_device(dummy_input)

        # Warmup passes
        with torch.inference_mode(), accelerator.get_autocast_context():
            for _ in range(10):
                _ = model(dummy_input)
        accelerator.synchronize()

        # Timed passes
        latencies = []
        with torch.inference_mode(), accelerator.get_autocast_context():
            for _ in range(num_batches):
                start = time.perf_counter()
                _ = model(dummy_input)
                accelerator.synchronize()
                latencies.append((time.perf_counter() - start) * 1000.0)

        avg_latency_ms = sum(latencies) / len(latencies)
        qps = (bsz * num_batches) / (sum(latencies) / 1000.0)

        print(f"{bsz:<12} | {avg_latency_ms:<18.2f} | {qps:<18.1f}")

    print("=" * 65)

if __name__ == "__main__":
    run_benchmark()
