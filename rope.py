import torch
import torch.nn as nn


# ============================================================
# ROTATE HALF
# ============================================================

def rotate_half(
    x
):

    x1 = x[
        ...,
        ::2
    ]

    x2 = x[
        ...,
        1::2
    ]

    return torch.stack(

        (
            -x2,
            x1
        ),

        dim=-1

    ).flatten(
        start_dim=-2
    )


# ============================================================
# ROTARY EMBEDDING
# ============================================================

class RotaryEmbedding(
    nn.Module
):

    def __init__(
        self,
        dim,
        base=10000,
        max_position_embeddings=8192
    ):

        super().__init__()

        assert (

            dim % 2 == 0

        ), (

            "RoPE dimension "
            "must be even"

        )

        self.dim = dim

        self.base = base

        self.max_position_embeddings = (
            max_position_embeddings
        )

        inv_freq = 1.0 / (

            base ** (

                torch.arange(
                    0,
                    dim,
                    2
                ).float()

                /

                dim

            )

        )

        self.register_buffer(

            "inv_freq",

            inv_freq,

            persistent=False

        )

        self._build_cache()

    # ========================================================
    # BUILD CACHE
    # ========================================================

    def _build_cache(
        self
    ):

        t = torch.arange(

            self.max_position_embeddings,

            dtype=torch.float32

        )

        freqs = torch.outer(

            t,

            self.inv_freq

        )

        emb = torch.cat(

            (
                freqs,
                freqs
            ),

            dim=-1

        )

        self.register_buffer(

            "cos_cached",

            emb.cos(),

            persistent=False

        )

        self.register_buffer(

            "sin_cached",

            emb.sin(),

            persistent=False

        )
    # ========================================================
    # EXTEND CACHE
    # ========================================================

    def _extend_cache(
        self,
        seq_len
    ):

        if (
            seq_len
            <=
            self.cos_cached.size(0)
        ):
            return

        t = torch.arange(

            seq_len,

            dtype=torch.float32,

            device=self.inv_freq.device

        )

        freqs = torch.outer(

            t,

            self.inv_freq

        )

        emb = torch.cat(

            (
                freqs,
                freqs
            ),

            dim=-1

        )

        self.cos_cached = (
            emb.cos()
        )

        self.sin_cached = (
            emb.sin()
        )

    # ========================================================
    # GET COS/SIN
    # ========================================================

    def forward(
        self,
        seq_len,
        offset=0
    ):

        required_len = (

            seq_len
            +
            offset

        )

        self._extend_cache(
            required_len
        )

        cos = self.cos_cached[
            offset:
            offset + seq_len
        ]

        sin = self.sin_cached[
            offset:
            offset + seq_len
        ]

        return (
            cos,
            sin
        )
# ============================================================
# APPLY ROTARY POSITION EMBEDDING
# ============================================================


def apply_rotary_pos_emb(

    q,
    k,

    cos,
    sin

):
    """
    q,k:
        [B,H,S,D]

    cos,sin:
        [S,D]
    """

    cos = cos.unsqueeze(
        0
    ).unsqueeze(
        0
    )

    sin = sin.unsqueeze(
        0
    ).unsqueeze(
        0
    )

    q_embed = (

        q * cos

        +

        rotate_half(
            q
        ) * sin

    )

    k_embed = (

        k * cos

        +

        rotate_half(
            k
        ) * sin

    )

    return (

        q_embed,
        k_embed

    )
# ============================================================
# ROPE WRAPPER
# ============================================================


class RoPE(
    nn.Module
):

    def __init__(
        self,
        head_dim,
        max_seq_len=8192,
        base=10000
    ):

        super().__init__()

        self.rotary = RotaryEmbedding(

            dim=head_dim,

            base=base,

            max_position_embeddings=max_seq_len

        )

    # ========================================================
    # APPLY TO Q,K
    # ========================================================

    def apply_to_qk(

        self,

        q,
        k,

        offset=0

    ):

        seq_len = q.size(
            -2
        )

        cos, sin = self.rotary(

            seq_len=seq_len,

            offset=offset

        )

        cos = cos.to(
            q.device
        )

        sin = sin.to(
            q.device
        )

        return apply_rotary_pos_emb(

            q,
            k,

            cos,
            sin

        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(

        self,

        q,
        k,

        offset=0

    ):

        return self.apply_to_qk(

            q,
            k,

            offset

        )
