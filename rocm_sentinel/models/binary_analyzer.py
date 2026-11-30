import torch
import torch.nn as nn

class BinaryAnomalyDetector(nn.Module):
    """
    1D Convolutional Neural Network for Byte-Level Shellcode and Binary Anomaly Detection.
    """

    def __init__(
        self,
        num_embeddings: int = 257,
        embedding_dim: int = 32,
        conv_channels: int = 64
    ):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=0)
        self.features = nn.Sequential(
            nn.Conv1d(embedding_dim, conv_channels, kernel_size=8, stride=4, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.Conv1d(conv_channels, conv_channels * 2, kernel_size=8, stride=4, padding=2),
            nn.BatchNorm1d(conv_channels * 2),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1)
        )
        self.head = nn.Sequential(
            nn.Linear(conv_channels * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 2)  # [Benign, Malicious Shellcode/Anomaly]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, length]
        emb = self.embedding(x).transpose(1, 2)  # [batch_size, dim, length]
        feat = self.features(emb).squeeze(-1)
        return self.head(feat)

def tokenize_bytes(byte_data: bytes, max_len: int = 1024) -> torch.Tensor:
    """Convert raw byte stream to tensor representation."""
    raw = list(byte_data[:max_len])
    tokens = [b + 1 for b in raw]
    if len(tokens) < max_len:
        tokens.extend([0] * (max_len - len(tokens)))
    return torch.tensor([tokens], dtype=torch.long)
