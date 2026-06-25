import math
import torch
import torch.nn as nn

# ============================================================
# 1. Các Module Bổ Trợ (Embedding & Output Head)
# ============================================================


class GPTEmbedding(nn.Module):
    def __init__(self, vocab_size, max_seq_len, d_model):
        super().__init__()
        # Token embedding layer
        self.token = nn.Embedding(vocab_size, d_model)
        # Learned positional embedding layer
        self.position = nn.Embedding(max_seq_len, d_model)

    def forward(self, token_ids):
        seq_len = token_ids.size(1)
        device = token_ids.device

        # Tạo vector vị trí [0, 1, 2, ..., seq_len - 1]
        pos = torch.arange(0, seq_len, dtype=torch.long,
                           device=device).unsqueeze(0)

        # Tổng của token embedding và position embedding
        return self.token(token_ids) + self.position(pos)


class TiedOutputHead(nn.Module):
    def __init__(self, token_embedding_layer):
        super().__init__()
        # Chia sẻ trọng số (Weight Tying) với lớp Embedding để tiết kiệm tham số
        self.weight = token_embedding_layer.weight

    def forward(self, x):
        # Nhân ma trận ngược lại để tính logits cho từ vựng
        return torch.matmul(x, self.weight.t())


# ============================================================
# 2. Khối Transformer (Attention & FeedForward)
# ============================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        assert d_model % num_heads == 0, "d_model phải chia hết cho num_heads"

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Phép chiếu tuyến tính cho Q, K, V gom lại làm một
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        # Phép chiếu đầu ra (Projection)
        self.c_proj = nn.Linear(d_model, d_model)

        # Dropout layers
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.size()  # Batch size, Sequence length, Embedding dim (d_model)

        # Tính Q, K, V từ phép chiếu đơn
        q, k, v = self.c_attn(x).split(C, dim=2)

        # Biến đổi shape để tính toán Multi-head: (B, num_heads, T, head_dim)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Tính Scaled Dot-Product Attention: Q @ K.T / sqrt(d_k)
        # Tránh dùng LaTeX phức tạp, công thức tính scores cơ bản: (q @ k.T) * scale
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))

        # Áp dụng Causal Mask (Mặt nạ tam giác dưới để không nhìn thấy tương lai)
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        att = att.masked_fill(mask == 0, float('-inf'))

        # Softmax + Dropout
        att = torch.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Nhân với V và gộp các head lại với nhau
        y = att @ v  # (B, num_heads, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Chiếu tuyến tính đầu ra và áp dụng dropout
        y = self.resid_dropout(self.c_proj(y))
        return y


class FeedForward(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        # GPT truyền thống mở rộng chiều dữ liệu lên 4 lần ở lớp ẩn thức nhất
        self.c_fc = nn.Linear(d_model, 4 * d_model)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        # Sử dụng cấu trúc Pre-LN (LayerNorm trước khi vào Attention/FFN) giống GPT-2/GPT-3
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads, dropout)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model, dropout)

    def forward(self, x):
        # Residual Connection (Kết nối tắt)
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


# ============================================================
# 3. GPT Model Chính (Hoàn chỉnh hàm forward)
# ============================================================

class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        max_seq_len,
        num_layers,
        d_model,
        num_heads,
        dropout=0.1
    ):
        super().__init__()

        self.max_seq_len = max_seq_len

        # Khởi tạo khối Embedding
        self.embedding = GPTEmbedding(
            vocab_size,
            max_seq_len,
            d_model
        )

        # Danh sách các khối Transformer chồng lên nhau
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    dropout=dropout
                )
                for _ in range(num_layers)
            ]
        )

        # Lớp chuẩn hóa cuối cùng trước khi đưa vào Head
        self.ln_f = nn.LayerNorm(d_model)

        # Lớp đầu ra chia sẻ trọng số với Embedding
        self.head = TiedOutputHead(
            self.embedding.token
        )

    def forward(
        self,
        token_ids,
        past_kvs=None,   # Tránh lỗi khi tích hợp KV cache từ bên ngoài
        *args,
        **kwargs
    ):
        batch, seq_len = token_ids.shape

        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}"
            )

        # 1. Trích xuất Embedding (Tokens + Positions)
        x = self.embedding(token_ids)

        # 2. Đi qua các tầng Transformer xếp chồng
        for block in self.blocks:
            x = block(x)

        # 3. Chuẩn hóa tầng cuối
        x = self.ln_f(x)

        # 4. Tính toán phân phối xác suất từ vựng (Logits)
        logits = self.head(x)

        return logits

    def num_parameters(self):
        # Đếm tổng số lượng tham số học tập được trong mạng
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# 4. Chạy Thử Nghiệm Mẫu (Sanity Check)
# ============================================================
if __name__ == "__main__":
    # Khởi tạo các siêu tham số mô hình (Cấu hình siêu nhỏ để test nhanh)
    config = {
        "vocab_size": 1000,
        "max_seq_len": 128,
        "num_layers": 4,
        "d_model": 256,
        "num_heads": 4,
        "dropout": 0.1
    }

    print("--- Đang khởi tạo mô hình GPT ---")
    model = GPT(**config)
    print(f"Tổng số lượng tham số học được: {model.num_parameters():,}")

    # Tạo dữ liệu giả lập (Giả sử batch_size = 2, chiều dài chuỗi đầu vào = 10)
    dummy_input = torch.randint(0, config["vocab_size"], (2, 10))
    print(f"Kích thước tensor đầu vào (Batch, Seq_len): {dummy_input.shape}")

    # Chạy lan truyền xuôi (Forward Pass)
    with torch.no_grad():
        outputs = model(dummy_input)

    print(f"Kích thước tensor đầu ra (Logits): {outputs.shape}")
    print("--- Chạy thử thành công! ---")
