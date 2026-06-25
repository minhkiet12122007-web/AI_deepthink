import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from nn import (
    Module,
    Linear,
    Dropout
)

from rope import (
    RoPE
)

# ============================================================
# CAUSAL MASK
# ============================================================


def causal_mask(
    seq_len,
    device=None
):

    mask = torch.triu(

        torch.ones(
            seq_len,
            seq_len,
            dtype=torch.bool,
            device=device
        ),

        diagonal=1

    )

    return mask


# ============================================================
# FLASH ATTENTION
# ============================================================

class ScaledDotProductAttention(
    Module
):

    def __init__(
        self,
        dropout=0.1
    ):

        super().__init__()

        self.dropout_p = (
            dropout
        )

    def forward(
        self,
        Q,
        K,
        V,
        mask=None
    ):

        output = (

            F.scaled_dot_product_attention(

                Q,
                K,
                V,

                attn_mask=mask,

                dropout_p=self.dropout_p

                if self.training

                else

                0.0,

                is_causal=False

            )

        )

        return output, None


# ============================================================
# KV CACHE
# ============================================================

class KVCache:

    def __init__(
        self
    ):

        self.keys = None

        self.values = None

    # --------------------------------------------------------
    # CLEAR
    # --------------------------------------------------------

    def clear(
        self
    ):

        self.keys = None

        self.values = None

    # --------------------------------------------------------
    # LENGTH
    # --------------------------------------------------------

    @property
    def length(
        self
    ):

        if self.keys is None:

            return 0

        return self.keys.shape[2]

    # --------------------------------------------------------
    # APPEND
    # --------------------------------------------------------

    def append(
        self,
        k,
        v
    ):

        if self.keys is None:

            self.keys = k

            self.values = v

        else:

            self.keys = torch.cat(

                [
                    self.keys,
                    k
                ],

                dim=2

            )

            self.values = torch.cat(

                [
                    self.values,
                    v
                ],

                dim=2

            )

    # --------------------------------------------------------
    # GET
    # --------------------------------------------------------

    def get(
        self
    ):

        return (

            self.keys,

            self.values

        )
# ============================================================
# MULTI HEAD ATTENTION
# ============================================================


class MultiHeadAttention(
    Module
):

    def __init__(
        self,
        d_model,
        num_heads,
        dropout=0.1,
        use_rope=True
    ):

        super().__init__()

        assert (

            d_model
            %
            num_heads

            ==

            0

        ), (

            "d_model must be divisible "
            "by num_heads"

        )

        self.d_model = (
            d_model
        )

        self.num_heads = (
            num_heads
        )

        self.head_dim = (

            d_model

            //

            num_heads

        )

        self.use_rope = (
            use_rope
        )

        # ----------------------------------------------------
        # PROJECTIONS
        # ----------------------------------------------------

        self.Wq = Linear(
            d_model,
            d_model
        )

        self.Wk = Linear(
            d_model,
            d_model
        )

        self.Wv = Linear(
            d_model,
            d_model
        )

        self.Wo = Linear(
            d_model,
            d_model
        )

        # ----------------------------------------------------
        # ATTENTION
        # ----------------------------------------------------

        self.attention = (

            ScaledDotProductAttention(
                dropout
            )

        )

        # ----------------------------------------------------
        # ROPE
        # ----------------------------------------------------

        if self.use_rope:

            self.rope = RoPE(

                head_dim=self.head_dim

            )

    # ========================================================
    # SPLIT HEADS
    # ========================================================

    def split_heads(
        self,
        x
    ):

        B, S, _ = x.shape

        x = x.view(

            B,

            S,

            self.num_heads,

            self.head_dim

        )

        x = x.permute(

            0,
            2,
            1,
            3

        )

        return x

    # ========================================================
    # COMBINE HEADS
    # ========================================================

    def combine_heads(
        self,
        x
    ):

        B, H, S, D = (
            x.shape
        )

        x = x.permute(

            0,
            2,
            1,
            3

        )

        x = x.contiguous()

        x = x.view(

            B,

            S,

            H * D

        )

        return x
    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        x
    ):

        B, S, _ = x.shape

        # ----------------------------------------------------
        # QKV PROJECTION
        # ----------------------------------------------------

        Q = self.split_heads(

            self.Wq(
                x
            )

        )

        K = self.split_heads(

            self.Wk(
                x
            )

        )

        V = self.split_heads(

            self.Wv(
                x
            )

        )

        # ----------------------------------------------------
        # ROPE
        # ----------------------------------------------------

        if self.use_rope:

            Q, K = self.rope(

                Q,
                K

            )

        # ----------------------------------------------------
        # CAUSAL MASK
        # ----------------------------------------------------

        mask = causal_mask(

            S,

            device=x.device

        )

        mask = mask[

            None,
            None,
            :,
            :

        ]

        # ----------------------------------------------------
        # ATTENTION
        # ----------------------------------------------------

        out, _ = self.attention(

            Q,
            K,
            V,

            mask

        )

        # ----------------------------------------------------
        # MERGE HEADS
        # ----------------------------------------------------

        out = self.combine_heads(
            out
        )

        # ----------------------------------------------------
        # OUTPUT PROJECTION
        # ----------------------------------------------------

        out = self.Wo(
            out
        )

        return out
# ============================================================
# CACHED ATTENTION
# GPT / LLaMA INFERENCE
# ============================================================


class CachedAttention(
    MultiHeadAttention
):

    def __init__(
        self,
        d_model,
        num_heads,
        dropout=0.0,
        use_rope=True
    ):

        super().__init__(

            d_model=d_model,

            num_heads=num_heads,

            dropout=dropout,

            use_rope=use_rope

        )

        self.cache = KVCache()

    # ========================================================
    # RESET CACHE
    # ========================================================

    def reset_cache(
        self
    ):

        self.cache.clear()

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        x
    ):

        B, S, _ = x.shape

        # ----------------------------------------------------
        # QKV
        # ----------------------------------------------------

        Q = self.split_heads(

            self.Wq(
                x
            )

        )

        K = self.split_heads(

            self.Wk(
                x
            )

        )

        V = self.split_heads(

            self.Wv(
                x
            )

        )

        # ----------------------------------------------------
        # ROPE
        # ----------------------------------------------------

        if self.use_rope:

            Q, K = self.rope(
                Q,
                K
            )

        # ----------------------------------------------------
        # APPEND CACHE
        # ----------------------------------------------------

        self.cache.append(
            K,
            V
        )

        K_cache, V_cache = (

            self.cache.get()

        )

        total_len = (

            K_cache.shape[2]

        )

        # ----------------------------------------------------
        # MASK
        # ----------------------------------------------------

        mask = causal_mask(

            total_len,

            device=x.device

        )

        mask = mask[

            None,
            None,
            -S:,
            :

        ]

        # ----------------------------------------------------
        # ATTENTION
        # ----------------------------------------------------

        out, _ = self.attention(

            Q,

            K_cache,

            V_cache,

            mask

        )

        # ----------------------------------------------------
        # MERGE
        # ----------------------------------------------------

        out = self.combine_heads(
            out
        )

        out = self.Wo(
            out
        )

        return out
# ============================================================
# RESET ALL CACHES
# ============================================================


def reset_all_caches(
    module
):

    for child in module.modules():

        if isinstance(
            child,
            CachedAttention
        ):

            child.reset_cache()


# ============================================================
# COUNT PARAMETERS
# ============================================================

def count_attention_parameters(
    module
):

    total = 0

    for p in module.parameters():

        total += p.numel()

    return total


# ============================================================
# ATTENTION SUMMARY
# ============================================================

def attention_summary(
    module
):

    total = count_attention_parameters(
        module
    )

    print()

    print(
        "=" * 60
    )

    print(
        "ATTENTION SUMMARY"
    )

    print(
        "=" * 60
    )

    print(
        f"Parameters: {total:,}"
    )

    print(
        "=" * 60
    )

    print()


# ============================================================
# BENCHMARK
# ============================================================

@torch.no_grad()
def benchmark_attention(
    attention,
    batch_size=8,
    seq_len=512,
    d_model=768,
    device="cuda"
):

    attention.eval()

    attention.to(device)

    x = torch.randn(

        batch_size,

        seq_len,

        d_model,

        device=device

    )

    # warmup

    for _ in range(10):

        _ = attention(x)

    if device.startswith(
        "cuda"
    ):

        torch.cuda.synchronize()

    start = time.time()

    for _ in range(100):

        _ = attention(x)

    if device.startswith(
        "cuda"
    ):

        torch.cuda.synchronize()

    elapsed = (
        time.time()
        -
        start
    )

    print()

    print(
        "=" * 60
    )

    print(
        f"Benchmark: {elapsed:.4f}s"
    )

    print(
        f"Average: {elapsed / 100:.6f}s"
    )

    print(
        "=" * 60
    )

    print()

    return elapsed


# ============================================================
# TEST
# ============================================================

@torch.no_grad()
def test_attention():

    print()

    print(
        "Running Attention Test..."
    )

    attn = MultiHeadAttention(

        d_model=768,

        num_heads=12,

        dropout=0.1,

        use_rope=True

    )

    x = torch.randn(

        2,

        128,

        768

    )

    y = attn(x)

    print(
        "Input Shape :",
        x.shape
    )

    print(
        "Output Shape:",
        y.shape
    )

    assert y.shape == x.shape

    print(
        "PASSED"
    )

    print()


# ============================================================
# EXPORTS
# ============================================================

__all__ = [

    "causal_mask",

    "ScaledDotProductAttention",

    "KVCache",

    "MultiHeadAttention",

    "CachedAttention",

    "reset_all_caches",

    "count_attention_parameters",

    "attention_summary",

    "benchmark_attention",

    "test_attention"

]
