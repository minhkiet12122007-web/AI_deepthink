import torch
import torch.nn.functional as F


# =====================================================
# Initialization
# =====================================================

def zeros(*shape, device=None):
    return torch.zeros(
        *shape,
        dtype=torch.float32,
        device=device
    )


def ones(*shape, device=None):
    return torch.ones(
        *shape,
        dtype=torch.float32,
        device=device
    )


def randn(*shape, scale=0.02, device=None):
    return (
        torch.randn(
            *shape,
            dtype=torch.float32,
            device=device
        )
        * scale
    )


def xavier(
    in_dim,
    out_dim,
    device=None
):

    limit = (6.0 / (in_dim + out_dim)) ** 0.5

    return torch.empty(
        in_dim,
        out_dim,
        dtype=torch.float32,
        device=device
    ).uniform_(
        -limit,
        limit
    )


def kaiming(
    in_dim,
    out_dim,
    device=None
):

    std = (2.0 / in_dim) ** 0.5

    return (
        torch.randn(
            in_dim,
            out_dim,
            dtype=torch.float32,
            device=device
        )
        * std
    )


# =====================================================
# Basic Ops
# =====================================================

def matmul(a, b):
    return torch.matmul(a, b)


def transpose(x):

    if x.ndim == 2:
        return x.t()

    return x.transpose(-2, -1)


def reshape(x, shape):
    return x.reshape(shape)


def concat(xs, axis=-1):
    return torch.cat(
        xs,
        dim=axis
    )


def split(
    x,
    num_splits,
    axis=-1
):

    return torch.chunk(
        x,
        num_splits,
        dim=axis
    )


# =====================================================
# Activations
# =====================================================

def relu(x):
    return F.relu(x)


def gelu(x):
    return F.gelu(x)


def sigmoid(x):
    return torch.sigmoid(x)


def tanh(x):
    return torch.tanh(x)


# =====================================================
# Softmax
# =====================================================

def softmax(
    x,
    axis=-1
):

    return F.softmax(
        x,
        dim=axis
    )


# =====================================================
# Cross Entropy
# =====================================================

def cross_entropy(
    logits,
    targets
):

    return F.cross_entropy(
        logits,
        targets
    )


# =====================================================
# LayerNorm
# =====================================================

def layer_norm(
    x,
    gamma,
    beta,
    eps=1e-5
):

    mean = x.mean(
        dim=-1,
        keepdim=True
    )

    var = x.var(
        dim=-1,
        keepdim=True,
        unbiased=False
    )

    x_hat = (
        x - mean
    ) / torch.sqrt(
        var + eps
    )

    return (
        gamma * x_hat
        + beta
    )


# =====================================================
# Dropout
# =====================================================

def dropout(
    x,
    p=0.1,
    training=True
):

    return F.dropout(
        x,
        p=p,
        training=training
    )


# =====================================================
# Embedding Lookup
# =====================================================

def embedding_lookup(
    embedding_table,
    token_ids
):

    return embedding_table[
        token_ids
    ]


# =====================================================
# Positional Encoding
# =====================================================

def positional_encoding(
    seq_len,
    d_model,
    device=None
):

    pe = torch.zeros(
        seq_len,
        d_model,
        dtype=torch.float32,
        device=device
    )

    position = torch.arange(
        seq_len,
        dtype=torch.float32,
        device=device
    ).unsqueeze(1)

    div_term = torch.exp(

        torch.arange(
            0,
            d_model,
            2,
            dtype=torch.float32,
            device=device
        )

        *

        (
            -torch.log(
                torch.tensor(
                    10000.0,
                    device=device
                )
            )
            / d_model
        )

    )

    pe[:, 0::2] = torch.sin(
        position * div_term
    )

    pe[:, 1::2] = torch.cos(
        position * div_term
    )

    return pe


# =====================================================
# Attention Mask
# =====================================================

def causal_mask(
    seq_len,
    device=None
):

    mask = torch.triu(

        torch.ones(
            seq_len,
            seq_len,
            device=device
        ),

        diagonal=1

    )

    return mask * -1e9


# =====================================================
# Scaled Dot Product Attention
# =====================================================

def scaled_dot_attention(
    Q,
    K,
    V,
    mask=None
):

    dk = Q.shape[-1]

    scores = (

        Q

        @

        K.transpose(
            -2,
            -1
        )

    ) / (dk ** 0.5)

    if mask is not None:
        scores = scores + mask

    weights = F.softmax(
        scores,
        dim=-1
    )

    output = weights @ V

    return output, weights


# =====================================================
# Parameter Counter
# =====================================================

def count_params(params):

    return sum(
        p.numel()
        for p in params
    )


# =====================================================
# Sampling
# =====================================================

def top_k_logits(
    logits,
    k
):

    values, indices = torch.topk(
        logits,
        k
    )

    out = torch.full_like(
        logits,
        -1e9
    )

    out[indices] = values

    return out


def sample(
    logits,
    temperature=1.0
):

    logits = (
        logits / temperature
    )

    probs = F.softmax(
        logits,
        dim=-1
    )

    return torch.multinomial(
        probs,
        1
    ).item()
