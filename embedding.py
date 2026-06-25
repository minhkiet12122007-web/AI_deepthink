import torch
import torch.nn as nn
import torch.nn.functional as F

from nn import Module


# ============================================================
# Token Embedding
# ============================================================

class TokenEmbedding(
    Module
):

    def __init__(
        self,
        vocab_size,
        d_model
    ):

        super().__init__()

        self.vocab_size = (
            vocab_size
        )

        self.d_model = (
            d_model
        )

        self.weight = nn.Parameter(

            torch.randn(
                vocab_size,
                d_model
            )

            * 0.02

        )

    def forward(
        self,
        token_ids
    ):

        if not torch.is_tensor(
            token_ids
        ):

            token_ids = torch.tensor(
                token_ids,
                dtype=torch.long
            )

        token_ids = token_ids.long()

        return F.embedding(
            token_ids,
            self.weight
        )


# ============================================================
# Learned Position Embedding
# GPT-2 Style
# ============================================================

class PositionEmbedding(
    Module
):

    def __init__(
        self,
        max_seq_len,
        d_model
    ):

        super().__init__()

        self.max_seq_len = (
            max_seq_len
        )

        self.d_model = (
            d_model
        )

        self.weight = nn.Parameter(

            torch.randn(
                max_seq_len,
                d_model
            )

            * 0.02

        )

    def forward(
        self,
        seq_len,
        device=None
    ):

        positions = torch.arange(
            seq_len,
            device=device
        )

        return F.embedding(
            positions,
            self.weight
        )


# ============================================================
# Sinusoidal Embedding
# Transformer Paper
# ============================================================

class SinusoidalEmbedding(
    Module
):

    def __init__(
        self,
        max_seq_len,
        d_model
    ):

        super().__init__()

        pe = torch.zeros(
            max_seq_len,
            d_model,
            dtype=torch.float32
        )

        position = torch.arange(
            max_seq_len,
            dtype=torch.float32
        ).unsqueeze(1)

        div_term = torch.exp(

            torch.arange(
                0,
                d_model,
                2,
                dtype=torch.float32
            )

            *

            (

                -torch.log(
                    torch.tensor(
                        10000.0
                    )
                )

                /

                d_model

            )

        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        self.register_buffer(
            "pe",
            pe
        )

    def forward(
        self,
        seq_len
    ):

        return self.pe[
            :seq_len
        ]
# ============================================================
# GPT Embedding
# Token + Position
# ============================================================


class GPTEmbedding(
    Module
):

    def __init__(
        self,
        vocab_size,
        max_seq_len,
        d_model
    ):

        super().__init__()

        self.token = (
            TokenEmbedding(
                vocab_size,
                d_model
            )
        )

        self.position = (
            PositionEmbedding(
                max_seq_len,
                d_model
            )
        )

    def forward(
        self,
        token_ids
    ):

        batch, seq_len = (
            token_ids.shape
        )

        tok = self.token(
            token_ids
        )

        pos = self.position(
            seq_len,
            token_ids.device
        )

        pos = pos.unsqueeze(
            0
        ).expand(
            batch,
            seq_len,
            pos.shape[-1]
        )

        return tok + pos

# ============================================================
# LLaMA Embedding
# RoPE handled in Attention
# ============================================================


class LlamaEmbedding(
    Module
):

    def __init__(
        self,
        vocab_size,
        d_model
    ):

        super().__init__()

        self.token = (

            TokenEmbedding(
                vocab_size,
                d_model
            )

        )

    def forward(
        self,
        token_ids
    ):

        return self.token(
            token_ids
        )
# ============================================================
# Weight Tied LM Head
# ============================================================


class TiedOutputHead(
    Module
):

    def __init__(
        self,
        embedding_layer
    ):

        super().__init__()

        self.embedding = (
            embedding_layer
        )

    def forward(
        self,
        hidden_states
    ):

        logits = torch.matmul(

            hidden_states,

            self.embedding.weight.T

        )

        return logits

# ============================================================
# Standard Output Head
# ============================================================


class OutputHead(
    Module
):

    def __init__(
        self,
        d_model,
        vocab_size
    ):

        super().__init__()

        self.proj = nn.Linear(
            d_model,
            vocab_size
        )

        nn.init.normal_(
            self.proj.weight,
            mean=0.0,
            std=0.02
        )

        nn.init.zeros_(
            self.proj.bias
        )

    def forward(
        self,
        x
    ):

        return self.proj(
            x
        )
# ============================================================
# Embedding Dropout
# ============================================================


class EmbeddingDropout(
    Module
):

    def __init__(
        self,
        p=0.1
    ):

        super().__init__()

        self.dropout = nn.Dropout(
            p
        )

    def forward(
        self,
        x
    ):

        return self.dropout(
            x
        )
# ============================================================
# Embedding Stack
# ============================================================


class EmbeddingStack(
    Module
):

    def __init__(
        self,
        vocab_size,
        max_seq_len,
        d_model,
        dropout=0.1
    ):

        super().__init__()

        self.embedding = (

            GPTEmbedding(

                vocab_size,

                max_seq_len,

                d_model

            )

        )

        self.dropout = (

            EmbeddingDropout(
                dropout
            )

        )

    def forward(
        self,
        token_ids
    ):

        x = self.embedding(
            token_ids
        )

        x = self.dropout(
            x
        )

        return x
# ============================================================
# Utility
# ============================================================


def embedding_parameters(
    embedding
):

    return sum(

        p.numel()

        for p in embedding.parameters()

    )
