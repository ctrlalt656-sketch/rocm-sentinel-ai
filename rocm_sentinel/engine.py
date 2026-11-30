import torch
from typing import Dict, Any, List
from .accelerator import ROCmAccelerator
from .models.payload_detector import (
    PayloadAttentionClassifier,
    tokenize_payload,
    ATTACK_CLASSES
)
from .models.binary_analyzer import BinaryAnomalyDetector, tokenize_bytes

class SentinelInferenceEngine:
    """Production Inference Engine with AMD ROCm / HIP GPU dispatch."""

    def __init__(self):
        self.accelerator = ROCmAccelerator()
        self.payload_model = self.accelerator.to_device(PayloadAttentionClassifier())
        self.binary_model = self.accelerator.to_device(BinaryAnomalyDetector())
        self.payload_model.eval()
        self.binary_model.eval()

    @torch.inference_mode()
    def inspect_payload(self, text: str) -> Dict[str, Any]:
        """Scan string payload (HTTP param, header, body) for exploitation patterns."""
        tensor = tokenize_payload(text)
        tensor = self.accelerator.to_device(tensor)

        with self.accelerator.get_autocast_context():
            logits = self.payload_model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0)

        conf, pred_idx = torch.max(probs, dim=-1)
        pred_label = ATTACK_CLASSES[pred_idx.item()]
        confidence = float(conf.item())

        is_threat = pred_label != "benign"
        return {
            "threat_detected": is_threat,
            "classification": pred_label,
            "confidence_score": round(confidence, 4),
            "device": self.accelerator.config.device_name,
            "rocm_accelerated": self.accelerator.config.is_rocm,
            "probabilities": {
                label: round(float(probs[i].item()), 4)
                for i, label in enumerate(ATTACK_CLASSES)
            }
        }

    @torch.inference_mode()
    def inspect_binary(self, raw_bytes: bytes) -> Dict[str, Any]:
        """Analyze executable buffer or payload bytes for shellcode signatures."""
        tensor = tokenize_bytes(raw_bytes)
        tensor = self.accelerator.to_device(tensor)

        with self.accelerator.get_autocast_context():
            logits = self.binary_model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0)

        malicious_prob = float(probs[1].item())
        is_malicious = malicious_prob >= 0.5

        return {
            "shellcode_detected": is_malicious,
            "anomaly_score": round(malicious_prob, 4),
            "device": self.accelerator.config.device_name,
            "rocm_accelerated": self.accelerator.config.is_rocm
        }
