import torch
import torch.nn as nn
from typing import List, Dict

ATTACK_CLASSES = [
    "benign",
    "sqli",
    "xss",
    "command_injection",
    "path_traversal",
    "ssrf"
]

class PayloadAttentionClassifier(nn.Module):
    """
    Deep Neural Network combining Character Embeddings, Bidirectional LSTM,
    and Multi-Head Self-Attention for Web Attack Payload Classification.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_classes: int = len(ATTACK_CLASSES),
        dropout: float = 0.15
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch_size, seq_len]
        emb = self.embedding(x)
        lstm_out, _ = self.lstm(emb)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        pooled = self.norm(lstm_out + attn_out).mean(dim=1)
        logits = self.classifier(pooled)
        return logits

def tokenize_payload(text: str, max_len: int = 128) -> torch.Tensor:
    """Encode raw payload characters to ASCII byte token tensors."""
    raw_bytes = text.encode("utf-8", errors="ignore")[:max_len]
    tokens = [b % 255 + 1 for b in raw_bytes]
    if len(tokens) < max_len:
        tokens.extend([0] * (max_len - len(tokens)))
    return torch.tensor([tokens], dtype=torch.long)
