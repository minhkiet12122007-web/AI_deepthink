import torch
import torch.nn as nn
import torch.nn.functional as F

# Import chính xác các class từ file nn.py mới của bạn
from nn import Module, Linear, LayerNorm, Dropout
from attention import MultiHeadAttention

# ============================================================
# GELU ACTIVATION
# ============================================================


class GELU(Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x)


# ============================================================
# SwiGLU ACTIVATION (Chuẩn cấu trúc Llama/Gemma hiện đại)
# ============================================================
class SwiGLU(Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.gate = Linear(d_model, hidden_dim)
        self.up = Linear(d_model, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate(x)
        gate = gate * gate.sigmoid()  # Công thức Swish activation
        up = self.up(x)
        return gate * up


# ============================================================
# FEED FORWARD NETWORK (FFN)
# ============================================================
class FeedForward(Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        # Giữ nguyên kiến trúc dùng SwiGLU của bạn
        self.swiglu = SwiGLU(d_model, hidden_dim)
        self.down = Linear(hidden_dim, d_model)
        self.dropout = Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.swiglu(x)
        x = self.down(x)
        x = self.dropout(x)
        return x
# ============================================================
# TRANSFORMER DECODER BLOCK
# ============================================================


class TransformerBlock(Module):
    def __init__(self, d_model: int, num_heads: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        # Sử dụng MultiHeadAttention từ attention.py
        self.attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForward(
            d_model=d_model,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Kiến trúc Pre-LayerNorm chuẩn ổn định cho LLM
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ============================================================
# TRANSFORMER STACK
# ============================================================
class Transformer(Module):
    def __init__(self, num_layers: int, d_model: int, num_heads: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                hidden_dim=hidden_dim,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


# ============================================================
# PARAMETER COUNTER
# ============================================================
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ============================================================
# MODEL SUMMARY
# ============================================================
def model_summary(model: nn.Module):
    total = count_parameters(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 50)
    print(f"Total Parameters: {total:,}")
    print(f"Trainable Parameters: {trainable:,}")
    print("=" * 50)
