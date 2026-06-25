import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 1. BASE MODULE
# ============================================================


class Module(nn.Module):
    """
    Module cơ bản kế thừa từ nn.Module, tích hợp sẵn các hàm tiện ích
    để đếm tham số trực tiếp cho từng block hoặc toàn bộ mô hình.
    """

    def __init__(self):
        super().__init__()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# 2. LINEAR LAYER (Khởi tạo trọng số mặc định Kaiming)
# ============================================================
class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

        # Khởi tạo trọng số theo chuẩn Kaiming Normal (thích hợp cho ReLU/GELU)
        nn.init.kaiming_normal_(self.linear.weight, nonlinearity='relu')
        if bias:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


# ============================================================
# 3. ACTIVATION LAYERS
# ============================================================
class ReLU(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x)


class GELU(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x)


# ============================================================
# 4. DROPOUT LAYER
# ============================================================
class Dropout(Module):
    def __init__(self, p: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x)


# ============================================================
# 5. NORMALIZATION LAYERS (LayerNorm & RMSNorm)
# ============================================================
class LayerNorm(Module):
    """LayerNorm chuẩn cấu trúc GPT-2 / Transformer gốc"""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x)


class RMSNorm(Module):
    """RMSNorm chuẩn tốc độ cao (dùng trong Llama, Gemma và GPT hiện đại)"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Tính Root Mean Square theo chiều cuối cùng (d_model)
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight
    # ============================================================
    # 6. GLOBAL UTILITIES (Hàm tiện ích toàn cục)
    # ============================================================

    def freeze_model(model: nn.Module):
        """Đóng băng toàn bộ trọng số của mô hình (không update khi train)"""
        for p in model.parameters():
            p.requires_grad = False

    def unfreeze_model(model: nn.Module):
        """Mở đóng băng toàn bộ trọng số của mô hình"""
        for p in model.parameters():
            p.requires_grad = True

    def model_summary(model: nn.Module):
        """
        In ra bảng thống kê chi tiết số lượng tham số của mô hình
        giống như các thư viện Deep Learning chuyên nghiệp.
        """
        # Nếu model kế thừa từ lớp Module của chúng ta thì gọi thẳng hàm có sẵn
        if hasattr(model, 'count_parameters'):
            total_params = model.count_parameters()
            trainable_params = model.trainable_parameters()
        else:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel()
                                   for p in model.parameters() if p.requires_grad)

        non_trainable_params = total_params - trainable_params

        print("\n" + "=" * 50)
        print(f"{'MODEL PARAMETERS SUMMARY':^50}")
        print("=" * 50)
        print(f" Total Parameters      : {total_params:,}")
        print(f" Trainable Parameters   : {trainable_params:,}")
        print(f" Non-trainable Params   : {non_trainable_params:,}")
        print("=" * 50 + "\n")
